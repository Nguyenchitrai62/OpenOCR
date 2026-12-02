# OpenOCR (Pure PyTorch)

Pure **PyTorch** port of the finetuned Vietnamese **PP-OCRv5_server_rec** model (`PPHGNetV2_B4 + EncoderWithSVTR + CTCHead`), built to run, benchmark, and finetune in the same PyTorch/CUDA environment as `OpenOBB`, `OpenStroke`, and `YOLO` with **zero PaddlePaddle dependency**.

---

## Project Layout

```text
OpenOCR/
├── openocr/
│   ├── models/
│   │   ├── pphgnetv2.py        # Exact PyTorch PPHGNetV2_B4 (rec & det) + Conv-BN fusion
│   │   ├── svtr_neck.py        # Exact PyTorch EncoderWithSVTR (with PyTorch SDPA)
│   │   ├── ctc_head.py         # CTCHead (logits in train mode, softmax in eval mode)
│   │   └── ppocrv5_rec.py      # Full PPOCRv5Rec + .from_checkpoint() + .fuse()
│   ├── data/preprocess.py      # Exact Paddle-compatible RecResizeNorm (dynamic width + zero-pad)
│   ├── postprocess/ctc_decode.py # Exact CTCLabelDecode (258 classes incl. blank & space)
│   └── recognizer.py           # High-level TextRecognizer (FP32/FP16/BF16, fuse, channels_last, torch.compile)
├── tools/
│   ├── convert_paddle_to_pt.py # Cross-venv converter: Paddle PIR (inference.json+pdiparams) or .pdparams -> .pt
│   ├── verify_and_benchmark.py # Numerical parity check (max_abs_diff) + Paddle vs PyTorch speed benchmark
│   └── infer_rec.py            # Standalone CLI recognizer
├── models/
│   ├── ppocrv5_vi_rec.pt       # Converted PyTorch weights (72.30 MB, 258 Vietnamese/technical classes)
│   └── paddle_v5_rec_infer/    # Original Paddle PIR inference model for side-by-side GPU benchmarking
├── assets/test_rec/            # 9 sample Vietnamese text-line crops (short words + 932x44 long line)
└── tests/test_ppocrv5_rec.py   # Unit tests
```

---

## Verified Parity & CPU Benchmark (Windows CPU, 4 threads)

Verified across all 9 Vietnamese text-line crops in `assets/test_rec/` (including wide lines `932×44` and `722×39`):

| Metric / Runtime | Value |
|---|---|
| **Exact text match vs Paddle** | **9 / 9 (100%)** |
| **Max abs probability diff (`torch_fp32_eager` vs Paddle)** | **`8.08e-06`** |
| **Max abs probability diff (`torch_fp32_fused` vs Paddle)** | **`1.62e-05`** |
| **Model load / init (`Paddle Inference` vs `Torch eager` / `Torch fused`)** | `1159 ms` vs **`171 ms`** / **`460 ms`** |
| **Single-image CPU latency (`16.png`, `1×3×48×320`, 4 threads)** | |
| — Paddle Inference (CPU + oneDNN) | `~2019 ms/img` (median `2069 ms`) |
| — Paddle Inference (CPU, no oneDNN) | `~1969 ms/img` (median `2086 ms`) |
| — PyTorch `.pt` FP32 (eager) | `~1788 ms/img` |
| — **PyTorch `.pt` FP32 (Conv-BN fused)** | **`~1234 ms/img`** (median `1228 ms`, **~1.6× faster than Paddle CPU**) |

---

## Quickstart (Pure PyTorch — No PaddlePaddle Needed)

```bash
git clone https://github.com/Nguyenchitrai62/OpenOCR.git
cd OpenOCR
pip install -e .
```

### 1. Run inference on test images

```bash
# Auto-selects CUDA on GPU machines, CPU otherwise
python tools/infer_rec.py --ckpt models/ppocrv5_vi_rec.pt --input assets/test_rec --device auto --dtype fp32

# On GPU with FP16 + channels_last + Conv-BN fusion
python tools/infer_rec.py --ckpt models/ppocrv5_vi_rec.pt --input assets/test_rec --device cuda --dtype fp16 --channels-last
```

### 2. Benchmark on your GPU machine (PyTorch FP32 / FP16 / BF16 / `torch.compile`)

```bash
# Pure PyTorch GPU benchmark (tests eager, fused, fp16+fused, fp16+fused+channels_last, bf16+fused, compile)
python tools/verify_and_benchmark.py \
  --mode torch --device cuda \
  --warmup 5 --iters 30 --batch-size 16 --compile
```

To compare side-by-side against Paddle on the GPU machine (even if Paddle lives in a separate venv):

```bash
# In Paddle GPU venv (produces benchmark_outputs/paddle_ref_outputs.npz & paddle_bench.json)
python tools/verify_and_benchmark.py --mode paddle --device cuda --warmup 5 --iters 30 --batch-size 16

# In PyTorch GPU venv (verifies max_abs_diff + prints comparison table against Paddle)
python tools/verify_and_benchmark.py --mode torch --device cuda --warmup 5 --iters 30 --batch-size 16 --compile
```

### 3. Re-converting Paddle Weights (`.pdiparams` or `.pdparams`) to `.pt`

Supports cross-venv conversion so Paddle and PyTorch never conflict:

```bash
# Step 1 (Paddle venv)
python tools/convert_paddle_to_pt.py --stage dump-npz \
  --paddle-dir models/paddle_v5_rec_infer --npz-path tmp_weights.npz

# Step 2 (PyTorch venv)
python tools/convert_paddle_to_pt.py --stage build-pt \
  --npz-path tmp_weights.npz --output models/ppocrv5_vi_rec.pt
```

### 4. Run unit tests

```bash
python tests/test_ppocrv5_rec.py
```
