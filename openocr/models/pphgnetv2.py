"""Pure PyTorch implementation of PPHGNetV2 backbone (matching PaddleOCR PP-OCRv5)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def fuse_conv_bn_module(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fold a BatchNorm2d layer into its preceding Conv2d layer for inference."""
    fused = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
        padding_mode=conv.padding_mode,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)

    w_conv = conv.weight.detach().clone()
    b_conv = (
        conv.bias.detach().clone()
        if conv.bias is not None
        else torch.zeros(conv.out_channels, device=w_conv.device, dtype=w_conv.dtype)
    )

    std = torch.sqrt(bn.running_var.detach() + bn.eps)
    scale = bn.weight.detach() / std
    w_fused = w_conv * scale.view(-1, 1, 1, 1)
    b_fused = (b_conv - bn.running_mean.detach()) * scale + bn.bias.detach()

    with torch.no_grad():
        fused.weight.copy_(w_fused)
        fused.bias.copy_(b_fused)
    return fused


class ConvBNAct(nn.Module):
    """Conv2d + BatchNorm2d + optional ReLU, with exact Paddle SAME padding support."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]] = 3,
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, str, Tuple[int, int]] = 1,
        groups: int = 1,
        use_act: bool = True,
    ) -> None:
        super().__init__()
        self.use_act = use_act
        self.same_pad_k2 = isinstance(padding, str) and padding.upper() == "SAME" and kernel_size == 2

        if self.same_pad_k2:
            conv_padding: Union[int, Tuple[int, int]] = 0
        elif isinstance(padding, str):
            raise ValueError(f"Unsupported string padding={padding!r} for kernel_size={kernel_size}")
        else:
            if isinstance(kernel_size, int):
                conv_padding = (kernel_size - 1) // 2
            else:
                conv_padding = ((kernel_size[0] - 1) // 2, (kernel_size[1] - 1) // 2)

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=conv_padding,
            groups=groups,
            bias=False,
        )
        self.bn: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)
        self.act = nn.ReLU(inplace=True) if use_act else nn.Identity()

    def fuse(self) -> None:
        if self.bn is not None:
            self.conv = fuse_conv_bn_module(self.conv, self.bn)
            self.bn = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.same_pad_k2:
            # Paddle padding="SAME" with k=2, s=1 pads (left=0, right=1, top=0, bottom=1).
            x = F.pad(x, (0, 1, 0, 1), mode="constant", value=0.0)
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        x = self.act(x)
        return x


class LightConvBNAct(nn.Module):
    """Pointwise Conv (no act) followed by Depthwise Conv (with ReLU)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
    ) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            use_act=False,
        )
        self.conv2 = ConvBNAct(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            groups=out_channels,
            use_act=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class StemBlock(nn.Module):
    """PPHGNetV2 StemBlock matching PaddleOCR rec_pphgnetv2.py."""

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        text_rec: bool = True,
    ) -> None:
        super().__init__()
        self.stem1 = ConvBNAct(
            in_channels=in_channels,
            out_channels=mid_channels,
            kernel_size=3,
            stride=2,
        )
        self.stem2a = ConvBNAct(
            in_channels=mid_channels,
            out_channels=mid_channels // 2,
            kernel_size=2,
            stride=1,
            padding="SAME",
        )
        self.stem2b = ConvBNAct(
            in_channels=mid_channels // 2,
            out_channels=mid_channels,
            kernel_size=2,
            stride=1,
            padding="SAME",
        )
        self.stem3 = ConvBNAct(
            in_channels=mid_channels * 2,
            out_channels=mid_channels,
            kernel_size=3,
            stride=1 if text_rec else 2,
        )
        self.stem4 = ConvBNAct(
            in_channels=mid_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem1(x)
        x2 = self.stem2a(x)
        x2 = self.stem2b(x2)
        # Paddle MaxPool2D(k=2, s=1, ceil_mode=True, padding="SAME") ignores right/bottom pad.
        x1 = F.max_pool2d(F.pad(x, (0, 1, 0, 1), mode="constant", value=float("-inf")), kernel_size=2, stride=1)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class HGV2Block(nn.Module):
    """HGV2_Block with dense feature aggregation and squeeze-excitation 1x1 convs."""

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        layer_num: int = 6,
        identity: bool = False,
        light_block: bool = True,
    ) -> None:
        super().__init__()
        self.identity = identity
        self.layers = nn.ModuleList()
        for i in range(layer_num):
            c_in = in_channels if i == 0 else mid_channels
            if light_block:
                self.layers.append(LightConvBNAct(c_in, mid_channels, kernel_size=kernel_size))
            else:
                self.layers.append(ConvBNAct(c_in, mid_channels, kernel_size=kernel_size, stride=1))

        total_channels = in_channels + layer_num * mid_channels
        self.aggregation_squeeze_conv = ConvBNAct(
            in_channels=total_channels,
            out_channels=out_channels // 2,
            kernel_size=1,
            stride=1,
        )
        self.aggregation_excitation_conv = ConvBNAct(
            in_channels=out_channels // 2,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        outputs = [x]
        for layer in self.layers:
            x = layer(x)
            outputs.append(x)
        x = torch.cat(outputs, dim=1)
        x = self.aggregation_squeeze_conv(x)
        x = self.aggregation_excitation_conv(x)
        if self.identity:
            x = x + identity
        return x


class HGV2Stage(nn.Module):
    """HGV2_Stage with optional depthwise downsample followed by stacked HGV2Blocks."""

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        block_num: int,
        layer_num: int = 6,
        is_downsample: bool = True,
        light_block: bool = True,
        kernel_size: int = 3,
        stride: Union[int, Sequence[int]] = 2,
    ) -> None:
        super().__init__()
        self.is_downsample = is_downsample
        if is_downsample:
            stride_val = tuple(stride) if isinstance(stride, (list, tuple)) else stride
            self.downsample = ConvBNAct(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=3,
                stride=stride_val,
                groups=in_channels,
                use_act=False,
            )
        blocks: List[nn.Module] = []
        for i in range(block_num):
            blocks.append(
                HGV2Block(
                    in_channels=in_channels if i == 0 else out_channels,
                    mid_channels=mid_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    layer_num=layer_num,
                    identity=(i > 0),
                    light_block=light_block,
                )
            )
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_downsample:
            x = self.downsample(x)
        x = self.blocks(x)
        return x


class PPHGNetV2(nn.Module):
    """Pure PyTorch PPHGNetV2 backbone for PP-OCRv5 Rec and Det."""

    def __init__(
        self,
        stage_config: Dict[str, Sequence],
        stem_channels: Sequence[int] = (3, 32, 48),
        det: bool = False,
        text_rec: bool = True,
        out_indices: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.det = det
        self.text_rec = text_rec
        self.out_indices = list(out_indices) if out_indices is not None else [0, 1, 2, 3]

        self.stem = StemBlock(
            in_channels=stem_channels[0],
            mid_channels=stem_channels[1],
            out_channels=stem_channels[2],
            text_rec=text_rec,
        )

        self.stages = nn.ModuleList()
        stage_out_channels: List[int] = []
        for i, cfg in enumerate(stage_config.values()):
            (
                in_channels,
                mid_channels,
                out_channels,
                block_num,
                is_downsample,
                light_block,
                kernel_size,
                layer_num,
                stride,
            ) = cfg
            self.stages.append(
                HGV2Stage(
                    in_channels=in_channels,
                    mid_channels=mid_channels,
                    out_channels=out_channels,
                    block_num=block_num,
                    layer_num=layer_num,
                    is_downsample=is_downsample,
                    light_block=light_block,
                    kernel_size=kernel_size,
                    stride=stride,
                )
            )
            if i in self.out_indices:
                stage_out_channels.append(out_channels)

        self.out_channels: Union[int, List[int]] = (
            stage_out_channels if det else stage_config["stage4"][2]
        )

    def fuse(self) -> "PPHGNetV2":
        for m in self.modules():
            if isinstance(m, ConvBNAct):
                m.fuse()
        return self

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        x = self.stem(x)
        outs: List[torch.Tensor] = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if self.det and i in self.out_indices:
                outs.append(x)
        if self.det:
            return outs

        if self.text_rec:
            if self.training:
                # Matches PaddleOCR PPHGNetV2 training pooling (or adapt H->1, W//2 for multi-width)
                x = F.adaptive_avg_pool2d(x, (1, max(1, x.shape[-1] // 2)))
            else:
                x = F.avg_pool2d(x, kernel_size=(3, 2))
        return x


def pphgnetv2_b4_rec() -> PPHGNetV2:
    """Build PPHGNetV2_B4 configured for PP-OCRv5_server_rec."""
    stage_config = {
        # in_ch, mid_ch, out_ch, num_blocks, is_downsample, light_block, k, layer_num, stride
        "stage1": [48, 48, 128, 1, True, False, 3, 6, (2, 1)],
        "stage2": [128, 96, 512, 1, True, False, 3, 6, (1, 2)],
        "stage3": [512, 192, 1024, 3, True, True, 5, 6, (2, 1)],
        "stage4": [1024, 384, 2048, 1, True, True, 5, 6, (2, 1)],
    }
    return PPHGNetV2(stem_channels=(3, 32, 48), stage_config=stage_config, det=False, text_rec=True)


def pphgnetv2_b4_det() -> PPHGNetV2:
    """Build PPHGNetV2_B4 configured for PP-OCRv5_server_det."""
    stage_config = {
        "stage1": [48, 48, 128, 1, False, False, 3, 6, 2],
        "stage2": [128, 96, 512, 1, True, False, 3, 6, 2],
        "stage3": [512, 192, 1024, 3, True, True, 5, 6, 2],
        "stage4": [1024, 384, 2048, 1, True, True, 5, 6, 2],
    }
    return PPHGNetV2(stem_channels=(3, 32, 48), stage_config=stage_config, det=True, text_rec=False)
