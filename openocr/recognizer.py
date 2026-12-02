"""High-level pure PyTorch text recognizer with aspect-ratio batching & GPU optimizations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import cv2
import numpy as np
import torch

from openocr.data.preprocess import preprocess_batch
from openocr.models.ppocrv5_rec import PPOCRv5Rec
from openocr.postprocess.ctc_decode import CTCLabelDecode


@dataclass
class RecResult:
    text: str
    score: float


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _resolve_dtype(dtype: str, device: torch.device) -> torch.dtype:
    name = dtype.lower()
    if name in ("fp32", "float32"):
        return torch.float32
    if name in ("fp16", "float16"):
        if device.type != "cuda":
            raise ValueError("fp16 inference is only supported on CUDA devices.")
        return torch.float16
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype={dtype!r}. Choose from 'fp32', 'fp16', 'bf16'.")


def _load_bgr(image: Union[str, Path, np.ndarray]) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image
    img = cv2.imread(str(image))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image}")
    return img


class TextRecognizer:
    """Pure PyTorch PP-OCRv5 text recognizer (zero PaddlePaddle dependency)."""

    def __init__(
        self,
        checkpoint: Union[str, Path],
        device: str = "auto",
        dtype: str = "fp32",
        fuse: bool = True,
        channels_last: bool = False,
        compile_model: bool = False,
        compile_mode: str = "reduce-overhead",
        use_sdpa: bool = True,
        image_shape: Tuple[int, int, int] = (3, 48, 320),
        max_img_w: int = 3200,
    ) -> None:
        self.device = _resolve_device(device)
        self.dtype = _resolve_dtype(dtype, self.device)
        self.channels_last = channels_last and (self.device.type == "cuda")
        self.image_shape = image_shape
        self.max_img_w = max_img_w

        model, char_dict, meta = PPOCRv5Rec.from_checkpoint(
            checkpoint, map_location="cpu", use_sdpa=use_sdpa
        )
        model.eval()
        if fuse:
            model.fuse()

        model = model.to(device=self.device, dtype=self.dtype)
        if self.channels_last:
            model = model.to(memory_format=torch.channels_last)

        if compile_model:
            model = torch.compile(model, mode=compile_mode)

        self.model = model
        self.character_dict = char_dict
        self.meta = meta
        self.decoder = CTCLabelDecode(char_dict, use_space_char=bool(meta.get("use_space_char", True)))

    @torch.inference_mode()
    def forward_tensor(self, x: torch.Tensor) -> np.ndarray:
        """Run forward pass on an already preprocessed (B, 3, 48, W) tensor."""
        x = x.to(device=self.device, dtype=self.dtype, non_blocking=(self.device.type == "cuda"))
        if self.channels_last:
            x = x.to(memory_format=torch.channels_last)
        out = self.model(x)
        return out.float().cpu().numpy()

    @torch.inference_mode()
    def warmup(self, batch_size: int = 1, width: int = 320, iters: int = 3) -> None:
        dummy = torch.zeros((batch_size, self.image_shape[0], self.image_shape[1], width), dtype=self.dtype, device=self.device)
        if self.channels_last:
            dummy = dummy.to(memory_format=torch.channels_last)
        for _ in range(iters):
            _ = self.model(dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(
        self,
        images: Union[str, Path, np.ndarray, Sequence[Union[str, Path, np.ndarray]]],
        batch_size: int = 16,
        sort_by_ratio: bool = True,
        align_width_multiple: int = 1,
    ) -> List[RecResult]:
        """Recognize one or many cropped text-line images."""
        single_input = isinstance(images, (str, Path, np.ndarray))
        raw_list = [images] if single_input else list(images)
        if not raw_list:
            return []

        bgr_imgs = [_load_bgr(item) for item in raw_list]
        n = len(bgr_imgs)

        if sort_by_ratio and n > 1:
            ratios = [im.shape[1] / float(im.shape[0]) for im in bgr_imgs]
            order = list(np.argsort(ratios))
        else:
            order = list(range(n))

        results: List[RecResult] = [RecResult("", 0.0)] * n

        for start in range(0, n, batch_size):
            chunk_indices = order[start : start + batch_size]
            chunk_imgs = [bgr_imgs[i] for i in chunk_indices]
            batch_np = preprocess_batch(
                chunk_imgs,
                image_shape=self.image_shape,
                max_img_w=self.max_img_w,
                align_width_multiple=align_width_multiple,
            )
            probs = self.forward_tensor(torch.from_numpy(batch_np))
            decoded = self.decoder(probs)
            for orig_idx, (text, score) in zip(chunk_indices, decoded):
                results[orig_idx] = RecResult(text=text, score=score)

        return results
