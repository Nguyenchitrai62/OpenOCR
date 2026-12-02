"""Simple CLI for pure PyTorch text recognition."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openocr.recognizer import TextRecognizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpenOCR PyTorch PP-OCRv5 text recognition")
    parser.add_argument("--ckpt", type=Path, default=Path("models/ppocrv5_vi_rec.pt"))
    parser.add_argument("--input", type=Path, required=True, help="Image file or folder of cropped text lines")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-fuse", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    rec = TextRecognizer(
        checkpoint=args.ckpt,
        device=args.device,
        dtype=args.dtype,
        fuse=not args.no_fuse,
        channels_last=args.channels_last,
        compile_model=args.compile,
    )

    if args.input.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        paths = sorted([p for p in args.input.iterdir() if p.suffix.lower() in exts])
    else:
        paths = [args.input]

    t0 = time.perf_counter()
    results = rec.predict(paths, batch_size=args.batch_size)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    for p, res in zip(paths, results):
        print(f"{p.name:16s} | score={res.score:.4f} | {res.text}")
    print(f"\nProcessed {len(paths)} image(s) on {rec.device} ({args.dtype}) in {dt_ms:.2f} ms")


if __name__ == "__main__":
    main()
