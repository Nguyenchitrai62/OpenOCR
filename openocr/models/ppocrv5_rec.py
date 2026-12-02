"""Complete PP-OCRv5_server_rec model in pure PyTorch."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from openocr.models.ctc_head import CTCHead
from openocr.models.pphgnetv2 import pphgnetv2_b4_rec
from openocr.models.svtr_neck import EncoderWithSVTR


class PPOCRv5Rec(nn.Module):
    """Pure PyTorch PP-OCRv5_server_rec (PPHGNetV2_B4 + EncoderWithSVTR + CTCHead)."""

    def __init__(
        self,
        num_classes: int = 258,
        svtr_dims: int = 120,
        svtr_depth: int = 2,
        svtr_hidden_dims: int = 120,
        svtr_kernel_size: Tuple[int, int] = (1, 3),
        use_guide: bool = True,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        self.arch_config: Dict[str, Any] = {
            "model_name": "PP-OCRv5_server_rec",
            "num_classes": num_classes,
            "svtr_dims": svtr_dims,
            "svtr_depth": svtr_depth,
            "svtr_hidden_dims": svtr_hidden_dims,
            "svtr_kernel_size": list(svtr_kernel_size),
            "use_guide": use_guide,
        }
        self.backbone = pphgnetv2_b4_rec()
        self.neck = EncoderWithSVTR(
            in_channels=int(self.backbone.out_channels),
            dims=svtr_dims,
            depth=svtr_depth,
            hidden_dims=svtr_hidden_dims,
            use_guide=use_guide,
            kernel_size=svtr_kernel_size,
            use_sdpa=use_sdpa,
        )
        self.head = CTCHead(in_channels=self.neck.out_channels, out_channels=num_classes)
        self._fused = False

    def fuse(self) -> "PPOCRv5Rec":
        """Fold all Conv2d + BatchNorm2d layers for faster inference."""
        if not self._fused:
            self.eval()
            self.backbone.fuse()
            self.neck.fuse()
            self._fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        seq = self.neck(feat)
        out = self.head(seq)
        return out

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Union[str, Path],
        map_location: Union[str, torch.device] = "cpu",
        use_sdpa: bool = True,
    ) -> Tuple["PPOCRv5Rec", List[str], Dict[str, Any]]:
        """Load a self-contained .pt checkpoint saved by convert_paddle_to_pt.py."""
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        arch = ckpt.get("arch_config", {})
        kernel_size = tuple(arch.get("svtr_kernel_size", [1, 3]))
        model = cls(
            num_classes=int(arch.get("num_classes", 258)),
            svtr_dims=int(arch.get("svtr_dims", 120)),
            svtr_depth=int(arch.get("svtr_depth", 2)),
            svtr_hidden_dims=int(arch.get("svtr_hidden_dims", 120)),
            svtr_kernel_size=(int(kernel_size[0]), int(kernel_size[1])),
            use_guide=bool(arch.get("use_guide", True)),
            use_sdpa=use_sdpa,
        )
        model.load_state_dict(ckpt["state_dict"], strict=True)
        character_dict = list(ckpt["character_dict"])
        meta = dict(ckpt.get("meta", {}))
        return model, character_dict, meta
