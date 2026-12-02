"""Pure PyTorch implementation of SVTR sequence encoder neck (matching PaddleOCR PP-OCRv5)."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from openocr.models.pphgnetv2 import fuse_conv_bn_module


class ConvBNLayer(nn.Module):
    """Conv2d + BatchNorm2d + SiLU (Paddle Swish), with Conv-BN fusion support."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Sequence[int]] = 3,
        stride: Union[int, Sequence[int]] = 1,
        padding: Union[int, Sequence[int]] = 0,
        groups: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        k = tuple(kernel_size) if isinstance(kernel_size, (list, tuple)) else kernel_size
        s = tuple(stride) if isinstance(stride, (list, tuple)) else stride
        p = tuple(padding) if isinstance(padding, (list, tuple)) else padding
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=k,
            stride=s,
            padding=p,
            groups=groups,
            bias=bias,
        )
        self.norm: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)
        self.act = nn.SiLU(inplace=True)

    def fuse(self) -> None:
        if self.norm is not None:
            self.conv = fuse_conv_bn_module(self.conv, self.norm)
            self.norm = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        x = self.act(x)
        return x


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class GlobalAttention(nn.Module):
    """Multi-head self-attention matching PaddleOCR SVTR Global mixer."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = qk_scale or (self.head_dim ** -0.5)
        self.use_sdpa = use_sdpa and (qk_scale is None)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.attn_drop_p = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.use_sdpa:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.attn_drop_p if self.training else 0.0,
            )
        else:
            attn = (q * self.scale) @ k.transpose(-2, -1)
            attn = F.softmax(attn, dim=-1)
            attn = self.attn_drop(attn)
            out = attn @ v

        x = out.transpose(1, 2).reshape(b, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SVTRBlock(nn.Module):
    """Transformer block matching PaddleOCR Block(prenorm=False) -> Pre-LN residual."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        drop: float = 0.1,
        attn_drop: float = 0.1,
        eps: float = 1e-5,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.mixer = GlobalAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            use_sdpa=use_sdpa,
        )
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            drop=drop,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class EncoderWithSVTR(nn.Module):
    """Pure PyTorch EncoderWithSVTR matching PaddleOCR PP-OCRv5_server_rec."""

    def __init__(
        self,
        in_channels: int = 2048,
        dims: int = 120,
        depth: int = 2,
        hidden_dims: int = 120,
        use_guide: bool = True,
        num_heads: int = 8,
        qkv_bias: bool = True,
        mlp_ratio: float = 2.0,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.1,
        kernel_size: Tuple[int, int] = (1, 3),
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.use_guide = use_guide
        pad = (kernel_size[0] // 2, kernel_size[1] // 2)

        self.conv1 = ConvBNLayer(in_channels, in_channels // 8, kernel_size=kernel_size, padding=pad)
        self.conv2 = ConvBNLayer(in_channels // 8, hidden_dims, kernel_size=1, padding=0)
        self.svtr_block = nn.ModuleList(
            [
                SVTRBlock(
                    dim=hidden_dims,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    eps=1e-5,
                    use_sdpa=use_sdpa,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dims, eps=1e-6)
        self.conv3 = ConvBNLayer(hidden_dims, in_channels, kernel_size=1, padding=0)
        self.conv4 = ConvBNLayer(2 * in_channels, in_channels // 8, kernel_size=kernel_size, padding=pad)
        self.conv1x1 = ConvBNLayer(in_channels // 8, dims, kernel_size=1, padding=0)
        self.out_channels = dims

    def fuse(self) -> "EncoderWithSVTR":
        for m in self.modules():
            if isinstance(m, ConvBNLayer):
                m.fuse()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.detach() if (self.use_guide and self.training) else x
        h = z
        z = self.conv1(z)
        z = self.conv2(z)

        b, c, height, width = z.shape
        z = z.flatten(2).transpose(1, 2)  # (B, H*W, C)
        for blk in self.svtr_block:
            z = blk(z)
        z = self.norm(z)

        z = z.reshape(b, height, width, c).permute(0, 3, 1, 2).contiguous()
        z = self.conv3(z)
        z = torch.cat((h, z), dim=1)
        z = self.conv1x1(self.conv4(z))
        # Im2Seq: (B, C, 1, W) -> (B, W, C)
        z = z.squeeze(2).transpose(1, 2)
        return z
