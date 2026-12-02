"""Convert PaddleOCR PP-OCRv5_server_rec weights (PIR or .pdparams) to pure PyTorch .pt.

Supports cross-venv conversion so PaddlePaddle and PyTorch never need to share an environment:
  Step 1 (Paddle venv):
    python tools/convert_paddle_to_pt.py --stage dump-npz \\
        --paddle-dir models/paddle_v5_rec_infer --npz-path tmp_weights.npz
  Step 2 (PyTorch venv):
    python tools/convert_paddle_to_pt.py --stage build-pt \\
        --npz-path tmp_weights.npz --output models/ppocrv5_vi_rec.pt
  Or single-step (if both paddle and torch are installed):
    python tools/convert_paddle_to_pt.py --stage all \\
        --paddle-dir models/paddle_v5_rec_infer --output models/ppocrv5_vi_rec.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_character_dict(paddle_dir: Path, dict_path: Path | None = None) -> List[str]:
    if dict_path is not None:
        lines = dict_path.read_text(encoding="utf-8").splitlines()
        return [line for line in lines if line != ""] + [" "] if " " not in lines else lines

    yml_path = paddle_dir / "inference.yml"
    if not yml_path.exists():
        raise FileNotFoundError(f"Cannot find inference.yml in {paddle_dir} and no --dict-path provided.")
    cfg = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
    char_dict = cfg["PostProcess"]["character_dict"]
    return [str(c) for c in char_dict]


def dump_pir_to_npz(paddle_dir: Path, npz_path: Path, dict_path: Path | None = None) -> None:
    """Extract ordered layer weights from Paddle 3.x PIR (inference.json + inference.pdiparams)."""
    import paddle

    json_path = paddle_dir / "inference.json"
    params_path = paddle_dir / "inference.pdiparams"
    if not json_path.exists() or not params_path.exists():
        raise FileNotFoundError(f"Expected inference.json and inference.pdiparams in {paddle_dir}")

    pir = json.loads(json_path.read_text(encoding="utf-8"))
    ops = pir["program"]["regions"][0]["blocks"][0]["ops"]

    id_to_param: Dict[int, Tuple[str, List[int]]] = {}
    layer_records: List[Dict[str, Any]] = []

    for op in ops:
        op_name = op["#"]
        if op_name == "p":
            pname = op["A"][3]
            shape = op["O"]["TT"]["D"][1]
            out_id = op["O"]["%"]
            id_to_param[out_id] = (pname, shape)
            continue

        p_in = []
        for inp in op.get("I", []):
            if isinstance(inp, dict) and "%" in inp and inp["%"] in id_to_param:
                p_in.append(id_to_param[inp["%"]][0])
        if not p_in:
            continue

        if op_name in ("1.conv2d", "1.depthwise_conv2d"):
            layer_records.append({"type": "conv", "params": {"weight": p_in[0]}})
        elif op_name in ("1.batch_norm_", "1.batch_norm"):
            bn_map: Dict[str, str] = {}
            for pname in p_in:
                if pname.endswith(".w_0"):
                    bn_map["weight"] = pname
                elif pname.endswith(".b_0"):
                    bn_map["bias"] = pname
                elif pname.endswith(".w_1"):
                    bn_map["running_mean"] = pname
                elif pname.endswith(".w_2"):
                    bn_map["running_var"] = pname
                else:
                    raise ValueError(f"Unexpected BN parameter name: {pname}")
            layer_records.append({"type": "bn", "params": bn_map})
        elif op_name == "1.layer_norm":
            ln_map: Dict[str, str] = {}
            for pname in p_in:
                if pname.endswith(".w_0"):
                    ln_map["weight"] = pname
                elif pname.endswith(".b_0"):
                    ln_map["bias"] = pname
                else:
                    raise ValueError(f"Unexpected LayerNorm parameter name: {pname}")
            layer_records.append({"type": "ln", "params": ln_map})
        elif op_name == "1.matmul":
            layer_records.append({"type": "linear_w", "params": {"weight": p_in[0]}})
        elif op_name == "1.add":
            if layer_records and layer_records[-1]["type"] == "linear_w":
                layer_records[-1]["type"] = "linear"
                layer_records[-1]["params"]["bias"] = p_in[0]
            else:
                raise ValueError(f"Unexpected add op with parameter {p_in}")
        else:
            raise ValueError(f"Unhandled op with parameters: {op_name} -> {p_in}")

    # Load actual weight values from PIR inference.pdiparams via Paddle static executor
    paddle.enable_static()
    exe = paddle.static.Executor(paddle.CPUPlace())
    paddle.static.io.load_inference_model(str(paddle_dir / "inference"), executor=exe)
    scope = paddle.static.global_scope()

    arrays: Dict[str, np.ndarray] = {}
    for _, (pname, _) in id_to_param.items():
        var = scope.find_var(pname)
        if var is None:
            raise KeyError(f"Parameter {pname} missing from loaded Paddle scope")
        arrays[pname] = np.array(var.get_tensor(), dtype=np.float32)
    paddle.disable_static()

    char_dict = _load_character_dict(paddle_dir, dict_path)
    manifest = {
        "format": "pir",
        "source_dir": str(paddle_dir),
        "layers": layer_records,
        "character_dict": char_dict,
    }
    arrays["__manifest_json__"] = np.array(json.dumps(manifest, ensure_ascii=False))
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, **arrays)
    print(
        f"[dump-npz] Extracted {len(id_to_param)} tensors ({len(layer_records)} layers), "
        f"dict={len(char_dict)} chars -> {npz_path}"
    )


def dump_pdparams_to_npz(pdparams_path: Path, npz_path: Path, dict_path: Path) -> None:
    """Extract hierarchical weights from Paddle dygraph training checkpoint (.pdparams)."""
    import paddle

    state = paddle.load(str(pdparams_path))
    arrays: Dict[str, np.ndarray] = {}
    key_list: List[str] = []
    for k, v in state.items():
        if k.startswith("head.gtc_head") or k.startswith("head.before_gtc"):
            continue
        if k in ("backbone.last_conv.weight", "backbone.fc.weight", "backbone.fc.bias"):
            continue
        arrays[k] = v.numpy().astype(np.float32)
        key_list.append(k)

    char_dict = _load_character_dict(pdparams_path.parent, dict_path)
    manifest = {
        "format": "pdparams",
        "source_file": str(pdparams_path),
        "keys": key_list,
        "character_dict": char_dict,
    }
    arrays["__manifest_json__"] = np.array(json.dumps(manifest, ensure_ascii=False))
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, **arrays)
    print(f"[dump-npz] Extracted {len(key_list)} dygraph tensors -> {npz_path}")


def _build_state_from_pir(model: Any, npz: Any, layers: List[Dict[str, Any]]) -> Dict[str, Any]:
    import torch
    import torch.nn as nn

    torch_layers: List[Tuple[str, str, nn.Module]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            torch_layers.append(("conv", name, module))
        elif isinstance(module, nn.BatchNorm2d):
            torch_layers.append(("bn", name, module))
        elif isinstance(module, nn.LayerNorm):
            torch_layers.append(("ln", name, module))
        elif isinstance(module, nn.Linear):
            torch_layers.append(("linear", name, module))

    if len(torch_layers) != len(layers):
        raise ValueError(
            f"Layer count mismatch: PyTorch model has {len(torch_layers)} parameterized layers, "
            f"Paddle PIR has {len(layers)}."
        )

    new_state: Dict[str, torch.Tensor] = {}
    for idx, ((t_type, t_name, t_mod), p_rec) in enumerate(zip(torch_layers, layers)):
        p_type = p_rec["type"]
        if t_type != p_type:
            raise ValueError(f"Layer #{idx} type mismatch: torch={t_type} ({t_name}) vs paddle={p_type}")

        p_params = p_rec["params"]
        if t_type == "conv":
            w = torch.from_numpy(npz[p_params["weight"]].copy())
            assert tuple(w.shape) == tuple(t_mod.weight.shape), (
                f"Shape mismatch at {t_name}.weight: paddle={tuple(w.shape)} vs torch={tuple(t_mod.weight.shape)}"
            )
            new_state[f"{t_name}.weight"] = w

        elif t_type == "bn":
            for sub in ("weight", "bias", "running_mean", "running_var"):
                arr = torch.from_numpy(npz[p_params[sub]].copy())
                expected = getattr(t_mod, sub).shape
                assert tuple(arr.shape) == tuple(expected), (
                    f"Shape mismatch at {t_name}.{sub}: paddle={tuple(arr.shape)} vs torch={tuple(expected)}"
                )
                new_state[f"{t_name}.{sub}"] = arr
            new_state[f"{t_name}.num_batches_tracked"] = torch.tensor(0, dtype=torch.long)

        elif t_type == "ln":
            for sub in ("weight", "bias"):
                arr = torch.from_numpy(npz[p_params[sub]].copy())
                expected = getattr(t_mod, sub).shape
                assert tuple(arr.shape) == tuple(expected), (
                    f"Shape mismatch at {t_name}.{sub}: paddle={tuple(arr.shape)} vs torch={tuple(expected)}"
                )
                new_state[f"{t_name}.{sub}"] = arr

        elif t_type == "linear":
            # Paddle Linear weight is [in_features, out_features]; PyTorch is [out_features, in_features].
            w = torch.from_numpy(npz[p_params["weight"]].copy()).t().contiguous()
            assert tuple(w.shape) == tuple(t_mod.weight.shape), (
                f"Shape mismatch at {t_name}.weight: paddle.T={tuple(w.shape)} vs torch={tuple(t_mod.weight.shape)}"
            )
            new_state[f"{t_name}.weight"] = w
            if "bias" in p_params:
                b = torch.from_numpy(npz[p_params["bias"]].copy())
                assert tuple(b.shape) == tuple(t_mod.bias.shape), (
                    f"Shape mismatch at {t_name}.bias: paddle={tuple(b.shape)} vs torch={tuple(t_mod.bias.shape)}"
                )
                new_state[f"{t_name}.bias"] = b

    return new_state


def _build_state_from_pdparams(model: Any, npz: Any, keys: List[str]) -> Dict[str, Any]:
    import torch

    torch_sd = model.state_dict()
    new_state: Dict[str, torch.Tensor] = {}

    for k in keys:
        t_key = k
        t_key = t_key.replace("head.ctc_encoder.encoder.", "neck.")
        t_key = t_key.replace("head.ctc_head.", "head.")
        t_key = t_key.replace("._mean", ".running_mean")
        t_key = t_key.replace("._variance", ".running_var")

        if t_key not in torch_sd:
            raise KeyError(f"Mapped key {t_key!r} (from {k!r}) not found in PPOCRv5Rec state_dict")

        arr = npz[k].copy()
        tensor = torch.from_numpy(arr)
        target_shape = tuple(torch_sd[t_key].shape)
        if tensor.ndim == 2 and tuple(tensor.shape) != target_shape and tuple(tensor.t().shape) == target_shape:
            tensor = tensor.t().contiguous()
        assert tuple(tensor.shape) == target_shape, (
            f"Shape mismatch for {t_key}: paddle={tuple(tensor.shape)} vs torch={target_shape}"
        )
        new_state[t_key] = tensor

    for k, v in torch_sd.items():
        if k.endswith("num_batches_tracked") and k not in new_state:
            new_state[k] = torch.zeros_like(v)

    return new_state


def build_pt_from_npz(npz_path: Path, output_path: Path) -> None:
    """Build and save self-contained PyTorch .pt checkpoint from extracted .npz bundle."""
    import torch

    from openocr.models.ppocrv5_rec import PPOCRv5Rec

    npz = np.load(npz_path, allow_pickle=False)
    manifest = json.loads(str(npz["__manifest_json__"].item()))
    char_dict: List[str] = manifest["character_dict"]

    # Determine exact num_classes directly from the final CTC Linear weight
    if manifest["format"] == "pir":
        last_linear = [l for l in manifest["layers"] if l["type"] == "linear"][-1]
        num_classes = int(npz[last_linear["params"]["weight"]].shape[1])
    elif manifest["format"] == "pdparams":
        num_classes = int(npz["head.ctc_head.fc.weight"].shape[1])
    else:
        raise ValueError(f"Unknown manifest format: {manifest['format']}")

    use_space_char = num_classes == len(char_dict) + 2
    if not use_space_char and num_classes != len(char_dict) + 1:
        raise ValueError(
            f"Unexpected vocab size: num_classes={num_classes} vs len(char_dict)={len(char_dict)}"
        )

    model = PPOCRv5Rec(num_classes=num_classes)
    if manifest["format"] == "pir":
        new_state = _build_state_from_pir(model, npz, manifest["layers"])
    else:
        new_state = _build_state_from_pdparams(model, npz, manifest["keys"])

    model.load_state_dict(new_state, strict=True)
    model.eval()

    ckpt = {
        "state_dict": model.state_dict(),
        "arch_config": model.arch_config,
        "character_dict": char_dict,
        "meta": {
            "source_format": manifest["format"],
            "num_classes": num_classes,
            "num_chars": len(char_dict),
            "use_space_char": use_space_char,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[build-pt] Saved PyTorch checkpoint ({size_mb:.2f} MB, {num_classes} classes) -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Paddle PP-OCRv5_server_rec to PyTorch .pt")
    parser.add_argument("--stage", choices=["dump-npz", "build-pt", "all"], default="all")
    parser.add_argument("--paddle-dir", type=Path, help="Paddle PIR inference directory (inference.json + pdiparams)")
    parser.add_argument("--pdparams", type=Path, help="Paddle dygraph checkpoint (.pdparams)")
    parser.add_argument("--dict-path", type=Path, default=None, help="Optional character dict txt file")
    parser.add_argument("--npz-path", type=Path, default=Path("tmp_ppocrv5_weights.npz"))
    parser.add_argument("--output", type=Path, default=Path("models/ppocrv5_vi_rec.pt"))
    args = parser.parse_args()

    if args.stage in ("dump-npz", "all"):
        if args.paddle_dir is not None:
            dump_pir_to_npz(args.paddle_dir, args.npz_path, args.dict_path)
        elif args.pdparams is not None:
            if args.dict_path is None:
                raise ValueError("--dict-path is required when converting from .pdparams")
            dump_pdparams_to_npz(args.pdparams, args.npz_path, args.dict_path)
        else:
            raise ValueError("Provide either --paddle-dir or --pdparams for dump-npz stage.")

    if args.stage in ("build-pt", "all"):
        build_pt_from_npz(args.npz_path, args.output)


if __name__ == "__main__":
    main()
