"""Verify numerical parity and benchmark Paddle vs PyTorch PP-OCRv5_server_rec.

Works both:
  - Cross-venv (CPU or GPU with separate Paddle and PyTorch envs):
      1) Paddle env: python tools/verify_and_benchmark.py --mode paddle --device cpu --out-dir benchmark_outputs
      2) Torch env:  python tools/verify_and_benchmark.py --mode torch  --device cpu --out-dir benchmark_outputs
  - Single-env (if both paddle and torch are installed):
      python tools/verify_and_benchmark.py --mode both --device cuda --out-dir benchmark_outputs
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openocr.data.preprocess import RecResizeNorm, preprocess_batch
from openocr.postprocess.ctc_decode import CTCLabelDecode


def list_test_images(image_dir: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    paths = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in exts])
    if not paths:
        raise FileNotFoundError(f"No test images found in {image_dir}")
    return paths


def run_paddle_benchmark(
    paddle_dir: Path,
    image_dir: Path,
    out_dir: Path,
    device: str,
    warmup: int,
    iters: int,
    batch_size: int,
    cpu_threads: int,
) -> Dict[str, Any]:
    import paddle
    from paddle.inference import Config, create_predictor

    out_dir.mkdir(parents=True, exist_ok=True)
    yml_cfg = yaml.safe_load((paddle_dir / "inference.yml").read_text(encoding="utf-8"))
    char_dict = [str(c) for c in yml_cfg["PostProcess"]["character_dict"]]
    decoder = CTCLabelDecode(char_dict, use_space_char=True)
    preproc = RecResizeNorm(image_shape=(3, 48, 320), max_img_w=3200)

    img_paths = list_test_images(image_dir)
    imgs = [cv2.imread(str(p)) for p in img_paths]
    single_inputs = [preproc(im)[None, ...] for im in imgs]

    # Build Paddle Inference optimized predictor (oneDNN on CPU, CUDA on GPU)
    config = Config(str(paddle_dir / "inference.json"), str(paddle_dir / "inference.pdiparams"))
    if device == "cuda":
        config.enable_use_gpu(1024, 0)
    else:
        config.disable_gpu()
        config.enable_mkldnn()
        config.set_mkldnn_cache_capacity(10)
        config.set_cpu_math_library_num_threads(cpu_threads)
    config.enable_new_ir(True)
    config.enable_new_executor(True)
    config.switch_ir_optim(True)
    config.disable_glog_info()
    predictor = create_predictor(config)

    in_name = predictor.get_input_names()[0]
    out_name = predictor.get_output_names()[0]
    in_handle = predictor.get_input_handle(in_name)
    out_handle = predictor.get_output_handle(out_name)

    def forward_paddle(arr: np.ndarray) -> np.ndarray:
        in_handle.copy_from_cpu(np.ascontiguousarray(arr, dtype=np.float32))
        predictor.run()
        return out_handle.copy_to_cpu()

    # 1. Exact reference outputs on every single image
    print(f"[Paddle] Running parity pass on {len(img_paths)} images...", flush=True)
    ref_arrays: Dict[str, np.ndarray] = {}
    per_image_records: List[Dict[str, Any]] = []
    t_ref0 = time.perf_counter()
    for p, x in zip(img_paths, single_inputs):
        probs = forward_paddle(x)
        text, score = decoder(probs)[0]
        ref_arrays[p.name] = probs.astype(np.float32)
        per_image_records.append(
            {
                "image": p.name,
                "input_shape": list(x.shape),
                "output_shape": list(probs.shape),
                "text": text,
                "score": round(float(score), 6),
            }
        )
    print(f"[Paddle] Parity pass done in {(time.perf_counter() - t_ref0):.2f}s", flush=True)

    np.savez(out_dir / "paddle_ref_outputs.npz", **ref_arrays)

    # 2. Benchmark batch=1 (forward only across all test images)
    for _ in range(warmup):
        for x in single_inputs:
            _ = forward_paddle(x)

    single_times_ms: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        for x in single_inputs:
            _ = forward_paddle(x)
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)
    print(f"[Paddle] batch=1 done: {np.mean(single_times_ms):.1f} ms/pass", flush=True)

    # 3. Benchmark batched forward (aspect-ratio sorted batches)
    ratios = [im.shape[1] / float(im.shape[0]) for im in imgs]
    order = list(np.argsort(ratios))
    batches = [
        preprocess_batch([imgs[i] for i in order[s : s + batch_size]])
        for s in range(0, len(imgs), batch_size)
    ]
    for _ in range(warmup):
        for b in batches:
            _ = forward_paddle(b)

    batch_times_ms: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        for b in batches:
            _ = forward_paddle(b)
        batch_times_ms.append((time.perf_counter() - t0) * 1000.0)
    print(f"[Paddle] batch={batch_size} done: {np.mean(batch_times_ms):.1f} ms/pass", flush=True)

    n_imgs = len(imgs)
    summary = {
        "backend": f"paddle_inference ({'gpu' if device == 'cuda' else 'cpu+onednn'})",
        "paddle_version": paddle.__version__,
        "device": device,
        "cpu_threads": cpu_threads,
        "num_images": n_imgs,
        "batch_size": batch_size,
        "iters": iters,
        "single_total_mean_ms": float(np.mean(single_times_ms)),
        "single_total_median_ms": float(np.median(single_times_ms)),
        "single_per_img_ms": float(np.mean(single_times_ms) / n_imgs),
        "single_ips": float(n_imgs / (np.mean(single_times_ms) / 1000.0)),
        "batched_total_mean_ms": float(np.mean(batch_times_ms)),
        "batched_total_median_ms": float(np.median(batch_times_ms)),
        "batched_per_img_ms": float(np.mean(batch_times_ms) / n_imgs),
        "batched_ips": float(n_imgs / (np.mean(batch_times_ms) / 1000.0)),
        "predictions": per_image_records,
    }
    (out_dir / "paddle_bench.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[Paddle] {summary['backend']} (N={n_imgs} images, iters={iters})")
    print(
        f"  batch=1 : total={summary['single_total_mean_ms']:.2f} ms | "
        f"{summary['single_per_img_ms']:.2f} ms/img | {summary['single_ips']:.2f} img/s"
    )
    print(
        f"  batch={batch_size:<2d}: total={summary['batched_total_mean_ms']:.2f} ms | "
        f"{summary['batched_per_img_ms']:.2f} ms/img | {summary['batched_ips']:.2f} img/s"
    )
    for rec in per_image_records:
        print(f"  {rec['image']:8s} {str(rec['input_shape']):18s} score={rec['score']:.4f} | {rec['text']!r}")
    return summary


def _bench_single_torch_variant(
    name: str,
    ckpt_path: Path,
    single_inputs: List[np.ndarray],
    batches: List[np.ndarray],
    img_paths: List[Path],
    device: str,
    dtype: str,
    fuse: bool,
    channels_last: bool,
    compile_model: bool,
    warmup: int,
    iters: int,
    paddle_ref_npz: Any | None,
    paddle_preds_by_name: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    import torch

    from openocr.recognizer import TextRecognizer

    rec = TextRecognizer(
        checkpoint=ckpt_path,
        device=device,
        dtype=dtype,
        fuse=fuse,
        channels_last=channels_last,
        compile_model=compile_model,
    )

    single_tensors = [torch.from_numpy(x) for x in single_inputs]
    batch_tensors = [torch.from_numpy(b) for b in batches]

    # Pre-stage GPU tensors to measure pure model forward (fair vs Paddle copy_from_cpu optional)
    def sync() -> None:
        if rec.device.type == "cuda":
            torch.cuda.synchronize(rec.device)

    # 1. Parity & accuracy check
    max_diffs: List[float] = []
    mean_diffs: List[float] = []
    exact_matches = 0
    predictions: List[Dict[str, Any]] = []

    for p, t_in in zip(img_paths, single_tensors):
        probs = rec.forward_tensor(t_in)
        text, score = rec.decoder(probs)[0]
        rec_item: Dict[str, Any] = {
            "image": p.name,
            "text": text,
            "score": round(float(score), 6),
        }
        if paddle_ref_npz is not None and p.name in paddle_ref_npz:
            ref = paddle_ref_npz[p.name]
            diff = np.abs(probs - ref)
            md = float(diff.max())
            ad = float(diff.mean())
            max_diffs.append(md)
            mean_diffs.append(ad)
            if p.name in paddle_preds_by_name:
                p_text = paddle_preds_by_name[p.name]["text"]
            else:
                p_text = rec.decoder(ref)[0][0]
            matched = text == p_text
            if matched:
                exact_matches += 1
            rec_item["max_abs_diff"] = md
            rec_item["mean_abs_diff"] = ad
            rec_item["text_match_paddle"] = matched
        predictions.append(rec_item)

    # 2. Benchmark batch=1
    for _ in range(warmup):
        for t_in in single_tensors:
            _ = rec.forward_tensor(t_in)
    sync()

    single_times_ms: List[float] = []
    for _ in range(iters):
        sync()
        t0 = time.perf_counter()
        for t_in in single_tensors:
            _ = rec.forward_tensor(t_in)
        sync()
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. Benchmark batched
    for _ in range(warmup):
        for b_in in batch_tensors:
            _ = rec.forward_tensor(b_in)
    sync()

    batch_times_ms: List[float] = []
    for _ in range(iters):
        sync()
        t0 = time.perf_counter()
        for b_in in batch_tensors:
            _ = rec.forward_tensor(b_in)
        sync()
        batch_times_ms.append((time.perf_counter() - t0) * 1000.0)

    n_imgs = len(img_paths)
    return {
        "variant": name,
        "device": str(rec.device),
        "dtype": dtype,
        "fuse": fuse,
        "channels_last": channels_last,
        "compile": compile_model,
        "max_abs_diff_overall": max(max_diffs) if max_diffs else None,
        "mean_abs_diff_overall": float(np.mean(mean_diffs)) if mean_diffs else None,
        "exact_text_matches": f"{exact_matches}/{n_imgs}" if max_diffs else None,
        "single_total_mean_ms": float(np.mean(single_times_ms)),
        "single_total_median_ms": float(np.median(single_times_ms)),
        "single_per_img_ms": float(np.mean(single_times_ms) / n_imgs),
        "single_ips": float(n_imgs / (np.mean(single_times_ms) / 1000.0)),
        "batched_total_mean_ms": float(np.mean(batch_times_ms)),
        "batched_total_median_ms": float(np.median(batch_times_ms)),
        "batched_per_img_ms": float(np.mean(batch_times_ms) / n_imgs),
        "batched_ips": float(n_imgs / (np.mean(batch_times_ms) / 1000.0)),
        "predictions": predictions,
    }


def run_torch_benchmark(
    ckpt_path: Path,
    image_dir: Path,
    out_dir: Path,
    device: str,
    warmup: int,
    iters: int,
    batch_size: int,
    cpu_threads: int,
    enable_compile: bool,
) -> Dict[str, Any]:
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_dev = "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    if resolved_dev == "cpu":
        torch.set_num_threads(cpu_threads)

    preproc = RecResizeNorm(image_shape=(3, 48, 320), max_img_w=3200)
    img_paths = list_test_images(image_dir)
    imgs = [cv2.imread(str(p)) for p in img_paths]
    single_inputs = [preproc(im)[None, ...] for im in imgs]

    ratios = [im.shape[1] / float(im.shape[0]) for im in imgs]
    order = list(np.argsort(ratios))
    batches = [
        preprocess_batch([imgs[i] for i in order[s : s + batch_size]])
        for s in range(0, len(imgs), batch_size)
    ]

    paddle_ref_path = out_dir / "paddle_ref_outputs.npz"
    paddle_bench_path = out_dir / "paddle_bench.json"
    paddle_ref_npz = np.load(paddle_ref_path) if paddle_ref_path.exists() else None
    paddle_bench = json.loads(paddle_bench_path.read_text(encoding="utf-8")) if paddle_bench_path.exists() else None
    paddle_preds_by_name = (
        {item["image"]: item for item in paddle_bench["predictions"]} if paddle_bench else {}
    )

    variants: List[Tuple[str, str, bool, bool, bool]] = [
        ("torch_fp32_eager", "fp32", False, False, False),
        ("torch_fp32_fused", "fp32", True, False, False),
    ]
    if resolved_dev == "cuda":
        variants.extend(
            [
                ("torch_fp16_fused", "fp16", True, False, False),
                ("torch_fp16_fused_channels_last", "fp16", True, True, False),
                ("torch_bf16_fused", "bf16", True, False, False),
            ]
        )
        if enable_compile:
            variants.append(("torch_fp16_fused_compile", "fp16", True, True, True))

    results: List[Dict[str, Any]] = []
    for name, dt, fuse, cl, comp in variants:
        res = _bench_single_torch_variant(
            name=name,
            ckpt_path=ckpt_path,
            single_inputs=single_inputs,
            batches=batches,
            img_paths=img_paths,
            device=resolved_dev,
            dtype=dt,
            fuse=fuse,
            channels_last=cl,
            compile_model=comp,
            warmup=warmup,
            iters=iters,
            paddle_ref_npz=paddle_ref_npz,
            paddle_preds_by_name=paddle_preds_by_name,
        )
        results.append(res)

    payload = {
        "torch_version": torch.__version__,
        "device": resolved_dev,
        "gpu_name": torch.cuda.get_device_name(0) if resolved_dev == "cuda" else None,
        "cpu_threads": cpu_threads,
        "num_images": len(imgs),
        "batch_size": batch_size,
        "iters": iters,
        "variants": results,
    }
    (out_dir / "torch_bench.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Pretty comparison table
    print(f"\n=== COMPARISON SUMMARY (device={resolved_dev}, N={len(imgs)} images, batch={batch_size}) ===")
    header = f"{'Runtime':32s} | {'B=1 ms/img':>10s} | {'B=N ms/img':>10s} | {'B=N img/s':>9s} | {'MaxDiff':>10s} | {'TextMatch':>9s}"
    print(header)
    print("-" * len(header))

    if paddle_bench is not None:
        print(
            f"{paddle_bench['backend'][:32]:32s} | "
            f"{paddle_bench['single_per_img_ms']:10.2f} | "
            f"{paddle_bench['batched_per_img_ms']:10.2f} | "
            f"{paddle_bench['batched_ips']:9.2f} | "
            f"{'0.00e+00':>10s} | "
            f"{'baseline':>9s}"
        )

    for r in results:
        md_str = f"{r['max_abs_diff_overall']:.2e}" if r["max_abs_diff_overall"] is not None else "n/a"
        tm_str = str(r["exact_text_matches"]) if r["exact_text_matches"] is not None else "n/a"
        print(
            f"{r['variant']:32s} | "
            f"{r['single_per_img_ms']:10.2f} | "
            f"{r['batched_per_img_ms']:10.2f} | "
            f"{r['batched_ips']:9.2f} | "
            f"{md_str:>10s} | "
            f"{tm_str:>9s}"
        )

    print("\n--- Per-image Parity (torch_fp32_eager vs Paddle) ---")
    for pred in results[0]["predictions"]:
        md = pred.get("max_abs_diff")
        md_txt = f"max_diff={md:.2e} match={pred.get('text_match_paddle')}" if md is not None else ""
        print(f"  {pred['image']:8s} score={pred['score']:.4f} {md_txt:30s} | {pred['text']!r}")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & benchmark Paddle vs PyTorch PP-OCRv5 Rec")
    parser.add_argument("--mode", choices=["paddle", "torch", "both"], default="both")
    parser.add_argument("--paddle-dir", type=Path, default=Path("models/paddle_v5_rec_infer"))
    parser.add_argument("--ckpt", type=Path, default=Path("models/ppocrv5_vi_rec.pt"))
    parser.add_argument("--image-dir", type=Path, default=Path("assets/test_rec"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmark_outputs"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--compile", action="store_true", help="Also benchmark torch.compile on GPU")
    args = parser.parse_args()

    if args.mode in ("paddle", "both"):
        p_dev = "cpu" if args.device == "auto" else args.device
        run_paddle_benchmark(
            paddle_dir=args.paddle_dir,
            image_dir=args.image_dir,
            out_dir=args.out_dir,
            device=p_dev,
            warmup=args.warmup,
            iters=args.iters,
            batch_size=args.batch_size,
            cpu_threads=args.cpu_threads,
        )

    if args.mode in ("torch", "both"):
        run_torch_benchmark(
            ckpt_path=args.ckpt,
            image_dir=args.image_dir,
            out_dir=args.out_dir,
            device=args.device,
            warmup=args.warmup,
            iters=args.iters,
            batch_size=args.batch_size,
            cpu_threads=args.cpu_threads,
            enable_compile=args.compile,
        )


if __name__ == "__main__":
    main()
