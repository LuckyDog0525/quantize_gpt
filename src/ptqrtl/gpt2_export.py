from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .mem import write_memh_signed, write_memh_unsigned
from .pack import pack_int8_to_words
from .quant import symmetric_quantize


def _load_transformers():
    try:
        import torch
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast
        from transformers.pytorch_utils import Conv1D
    except ImportError as exc:
        raise RuntimeError(
            "GPT-2 export requires torch and transformers. Install them before "
            "running the GPT-2 export script."
        ) from exc
    return torch, GPT2LMHeadModel, GPT2TokenizerFast, Conv1D


def _get_module_by_name(model, name: str):
    module = model
    for part in name.split("."):
        module = getattr(module, part)
    return module


def export_gpt2_layer_weight_int8(
    layer_name: str,
    model_name: str = "gpt2",
    output_dir: str | Path = "artifacts/quantized/gpt2_int8/layers",
    force: bool = False,
) -> dict:
    """Quantize one GPT-2 Conv1D/Linear weight and export packed INT8 words.

    This is a scaffold for the next phase: extracting real GPT-2 parameters for
    the RTL matrix-vector engine. It exports weights in (out_features,
    in_features) layout.
    """

    safe_layer_name = layer_name.replace(".", "_")
    out_dir = Path(output_dir) / safe_layer_name
    manifest_path = out_dir / "manifest.json"
    if not force and manifest_path.is_file():
        with manifest_path.open("r", encoding="ascii") as f:
            manifest = json.load(f)
        weight_words = manifest.get("files", {}).get("weight_words_mem")
        if weight_words and Path(weight_words).is_file():
            manifest["cache_hit"] = True
            return manifest

    torch, GPT2LMHeadModel, _GPT2TokenizerFast, Conv1D = _load_transformers()
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()

    layer = _get_module_by_name(model, layer_name)
    if isinstance(layer, Conv1D):
        weight = layer.weight.detach().t().contiguous()
        bias = layer.bias.detach() if layer.bias is not None else None
    elif isinstance(layer, torch.nn.Linear):
        weight = layer.weight.detach().contiguous()
        bias = layer.bias.detach() if layer.bias is not None else None
    else:
        raise TypeError(f"Unsupported layer type for {layer_name}: {type(layer)}")

    weight_np = weight.cpu().numpy().astype(np.float32)
    q_weight = symmetric_quantize(weight_np.reshape(-1), num_bits=8)
    q_matrix = q_weight.q.reshape(weight_np.shape)
    packed = pack_int8_to_words(q_matrix.reshape(-1), lanes=8)

    out_dir.mkdir(parents=True, exist_ok=True)

    write_memh_signed(out_dir / "weight_int8.mem", q_matrix.reshape(-1), width_bits=8)
    write_memh_unsigned(out_dir / "weight_words.mem", packed.words, width_bits=64)
    if bias is not None:
        np.save(out_dir / "bias_fp32.npy", bias.cpu().numpy().astype(np.float32))

    manifest = {
        "model_name": model_name,
        "layer_name": layer_name,
        "layout": "out_in",
        "shape": list(weight_np.shape),
        "weight_bits": 8,
        "weight_scale": q_weight.scale,
        "zero_point": 0,
        "packing": "int8x8_little_lane",
        "num_words": int(packed.words.size),
        "files": {
            "weight_int8_mem": str(out_dir / "weight_int8.mem"),
            "weight_words_mem": str(out_dir / "weight_words.mem"),
            "bias_fp32_npy": str(out_dir / "bias_fp32.npy") if bias is not None else None,
        },
        "cache_hit": False,
    }
    with manifest_path.open("w", encoding="ascii") as f:
        json.dump(manifest, f, indent=2)

    return manifest
