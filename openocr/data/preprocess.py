"""Image preprocessing matching PaddleOCR/PaddleX OCRReisizeNormImg."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import cv2
import numpy as np


class RecResizeNorm:
    """Exact PaddleOCR/PaddleX PP-OCRv5 text recognition resize & normalize."""

    def __init__(
        self,
        image_shape: Tuple[int, int, int] = (3, 48, 320),
        max_img_w: int = 3200,
    ) -> None:
        self.image_shape = image_shape
        self.max_img_w = max_img_w

    def resize_norm_img(self, img: np.ndarray, max_wh_ratio: float) -> np.ndarray:
        """Resize keeping aspect ratio, normalize to [-1, 1], and right-pad with 0.0."""
        img_c, img_h, _ = self.image_shape
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        assert img.shape[2] == img_c, f"Expected {img_c} channels, got {img.shape}"

        img_w = int(img_h * max_wh_ratio)
        if img_w > self.max_img_w:
            resized_image = cv2.resize(img, (self.max_img_w, img_h))
            resized_w = self.max_img_w
            img_w = self.max_img_w
        else:
            h, w = img.shape[:2]
            ratio = w / float(h)
            resized_w = min(img_w, int(math.ceil(img_h * ratio)))
            resized_image = cv2.resize(img, (resized_w, img_h))

        resized_image = resized_image.astype(np.float32)
        resized_image = resized_image.transpose((2, 0, 1)) / 255.0
        resized_image -= 0.5
        resized_image /= 0.5

        padded = np.zeros((img_c, img_h, img_w), dtype=np.float32)
        padded[:, :, :resized_w] = resized_image
        return padded

    def __call__(self, img: np.ndarray) -> np.ndarray:
        _, img_h, img_w = self.image_shape
        h, w = img.shape[:2]
        max_wh_ratio = max(img_w / float(img_h), w / float(h))
        return self.resize_norm_img(img, max_wh_ratio)


def preprocess_batch(
    imgs: Sequence[np.ndarray],
    image_shape: Tuple[int, int, int] = (3, 48, 320),
    max_img_w: int = 3200,
    align_width_multiple: int = 1,
) -> np.ndarray:
    """Preprocess a list of BGR images into a single (B, 3, H, W) float32 batch."""
    preproc = RecResizeNorm(image_shape=image_shape, max_img_w=max_img_w)
    _, img_h, img_w = image_shape
    max_wh_ratio = img_w / float(img_h)
    for img in imgs:
        h, w = img.shape[:2]
        max_wh_ratio = max(max_wh_ratio, w / float(h))

    if align_width_multiple > 1:
        raw_w = min(max_img_w, int(img_h * max_wh_ratio))
        aligned_w = min(max_img_w, int(math.ceil(raw_w / align_width_multiple) * align_width_multiple))
        max_wh_ratio = aligned_w / float(img_h)

    batch: List[np.ndarray] = [preproc.resize_norm_img(img, max_wh_ratio) for img in imgs]
    return np.stack(batch, axis=0)
