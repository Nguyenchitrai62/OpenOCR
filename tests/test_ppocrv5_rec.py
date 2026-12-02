"""Unit tests for pure PyTorch OpenOCR PP-OCRv5 Rec (works with pytest or plain python)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openocr.data.preprocess import RecResizeNorm, preprocess_batch
from openocr.models.ppocrv5_rec import PPOCRv5Rec
from openocr.postprocess.ctc_decode import CTCLabelDecode


def test_dynamic_width_forward_and_fuse_parity() -> None:
    torch.manual_seed(42)
    model = PPOCRv5Rec(num_classes=258).eval()

    for width in (160, 320, 640):
        x = torch.randn(2, 3, 48, width)
        with torch.inference_mode():
            out_unfused = model(x)
        assert out_unfused.shape == (2, width // 8, 258)
        assert torch.allclose(out_unfused.sum(dim=-1), torch.ones(2, width // 8), atol=1e-5)

    x_ref = torch.randn(2, 3, 48, 320)
    with torch.inference_mode():
        y_before = model(x_ref)
    model.fuse()
    with torch.inference_mode():
        y_after = model(x_ref)

    max_diff = (y_before - y_after).abs().max().item()
    assert max_diff < 1e-5, f"Conv-BN fuse drift too large: {max_diff}"


def test_train_mode_outputs_logits() -> None:
    model = PPOCRv5Rec(num_classes=258).train()
    x = torch.randn(2, 3, 48, 320)
    logits = model(x)
    assert logits.shape == (2, 40, 258)
    assert logits.requires_grad


def test_preprocess_and_ctc_decode() -> None:
    img_short = np.full((60, 120, 3), 127, dtype=np.uint8)
    img_long = np.full((44, 900, 3), 200, dtype=np.uint8)

    preproc = RecResizeNorm(image_shape=(3, 48, 320), max_img_w=3200)
    t_short = preproc(img_short)
    t_long = preproc(img_long)
    assert t_short.shape == (3, 48, 320)
    assert t_long.shape[1] == 48 and t_long.shape[2] > 320

    batch = preprocess_batch([img_short, img_long])
    assert batch.shape == (2, 3, 48, t_long.shape[2])

    decoder = CTCLabelDecode(["a", "b", "c"], use_space_char=True)
    probs = np.zeros((1, 6, 5), dtype=np.float32)
    for t, cls in enumerate([0, 1, 1, 0, 3, 4]):
        probs[0, t, cls] = 0.9
    text, score = decoder(probs)[0]
    assert text == "ac "
    assert abs(score - 0.9) < 1e-5


def test_converted_checkpoint_exists_and_runs() -> None:
    ckpt = REPO_ROOT / "models" / "ppocrv5_vi_rec.pt"
    if not ckpt.exists():
        return
    model, char_dict, meta = PPOCRv5Rec.from_checkpoint(ckpt, map_location="cpu")
    assert len(char_dict) == 256
    assert meta["num_classes"] == 258
    model.eval()
    with torch.inference_mode():
        y = model(torch.zeros(1, 3, 48, 320))
    assert y.shape == (1, 40, 258)


if __name__ == "__main__":
    for fn in (
        test_dynamic_width_forward_and_fuse_parity,
        test_train_mode_outputs_logits,
        test_preprocess_and_ctc_decode,
        test_converted_checkpoint_exists_and_runs,
    ):
        fn()
        print("PASS:", fn.__name__)
