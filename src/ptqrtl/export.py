from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .mem import write_memh_signed, write_memh_unsigned
from .pack import pack_int8_to_words
from .quant import dequantize_dot_acc, dot_product_acc_int32, symmetric_quantize


def export_dot_product_vectors(config: dict) -> dict:
    """Generate FP32 vectors, quantize them, and export RTL test vectors."""

    length = int(config["length"])
    seed = int(config.get("seed", 0))
    num_bits = int(config.get("num_bits", 8))
    output_dir = Path(config.get("output_dir", "artifacts/vectors/dot_product"))
    x_low, x_high = config.get("x_range", [-1.0, 1.0])
    w_low, w_high = config.get("w_range", [-1.0, 1.0])

    rng = np.random.default_rng(seed)
    x_fp32 = rng.uniform(float(x_low), float(x_high), size=length).astype(np.float32)
    w_fp32 = rng.uniform(float(w_low), float(w_high), size=length).astype(np.float32)

    x_q = symmetric_quantize(x_fp32, num_bits=num_bits)
    w_q = symmetric_quantize(w_fp32, num_bits=num_bits)
    acc = dot_product_acc_int32(x_q.q, w_q.q)
    y_dequant = dequantize_dot_acc(int(acc), x_q.scale, w_q.scale)
    y_fp32 = float(np.dot(x_fp32.astype(np.float64), w_fp32.astype(np.float64)))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_memh_signed(output_dir / "x.mem", x_q.q, width_bits=8)
    write_memh_signed(output_dir / "w.mem", w_q.q, width_bits=8)
    write_memh_signed(output_dir / "golden_acc.mem", np.asarray([acc]), width_bits=32)

    np.save(output_dir / "x_fp32.npy", x_fp32)
    np.save(output_dir / "w_fp32.npy", w_fp32)

    manifest = {
        "length": length,
        "seed": seed,
        "num_bits": num_bits,
        "x_scale": x_q.scale,
        "w_scale": w_q.scale,
        "zero_point": 0,
        "golden_acc_int32": int(acc),
        "dequantized_output": y_dequant,
        "fp32_dot_output": y_fp32,
        "absolute_dequant_error": abs(y_fp32 - y_dequant),
        "files": {
            "x_mem": str(output_dir / "x.mem"),
            "w_mem": str(output_dir / "w.mem"),
            "golden_acc_mem": str(output_dir / "golden_acc.mem"),
        },
    }

    with (output_dir / "manifest.json").open("w", encoding="ascii") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def export_mac8_stream_vectors(config: dict) -> dict:
    """Export vectors for the 64-bit streaming 8-lane MAC accelerator."""

    manifest = export_dot_product_vectors(config)
    output_dir = Path(config.get("output_dir", "artifacts/vectors/mac8_stream"))

    x_q = np.asarray([
        int(line.strip(), 16) for line in (output_dir / "x.mem").read_text(encoding="ascii").splitlines()
    ], dtype=np.uint8).view(np.int8)
    w_q = np.asarray([
        int(line.strip(), 16) for line in (output_dir / "w.mem").read_text(encoding="ascii").splitlines()
    ], dtype=np.uint8).view(np.int8)

    lanes = int(config.get("lanes", 8))
    x_packed = pack_int8_to_words(x_q, lanes=lanes)
    w_packed = pack_int8_to_words(w_q, lanes=lanes)

    write_memh_unsigned(output_dir / "x_words.mem", x_packed.words, width_bits=64)
    write_memh_unsigned(output_dir / "w_words.mem", w_packed.words, width_bits=64)

    manifest.update(
        {
            "lanes": lanes,
            "word_bits": 64,
            "num_words": int(x_packed.words.size),
            "padded_length": x_packed.padded_length,
            "packing": {
                "format": "int8x8_little_lane",
                "lane_0": "bits[7:0]",
                "lane_7": "bits[63:56]",
            },
            "files": {
                **manifest["files"],
                "x_words_mem": str(output_dir / "x_words.mem"),
                "w_words_mem": str(output_dir / "w_words.mem"),
            },
        }
    )

    with (output_dir / "manifest.json").open("w", encoding="ascii") as f:
        json.dump(manifest, f, indent=2)

    return manifest
