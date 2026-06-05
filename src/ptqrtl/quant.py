from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuantizedTensor:
    """Signed symmetric quantization result."""

    q: np.ndarray
    scale: float
    zero_point: int
    num_bits: int


def symmetric_quantize(values: np.ndarray, num_bits: int = 8) -> QuantizedTensor:
    """Quantize FP32 values to signed symmetric integers.

    For 8-bit quantization this uses the range [-127, 127]. The -128 value is
    intentionally left unused, which is common for symmetric weight/activation
    quantization.
    """

    if num_bits < 2:
        raise ValueError("num_bits must be at least 2")

    fp = np.asarray(values, dtype=np.float32)
    qmax = (1 << (num_bits - 1)) - 1
    max_abs = float(np.max(np.abs(fp))) if fp.size else 0.0
    scale = max_abs / qmax if max_abs > 0.0 else 1.0
    q = np.round(fp / scale)
    q = np.clip(q, -qmax, qmax).astype(np.int8 if num_bits == 8 else np.int32)
    return QuantizedTensor(q=q, scale=float(scale), zero_point=0, num_bits=num_bits)


def dot_product_acc_int32(x_q: np.ndarray, w_q: np.ndarray) -> np.int32:
    """Compute the RTL golden signed INT8 dot product with INT32 accumulation."""

    x_i32 = np.asarray(x_q, dtype=np.int32)
    w_i32 = np.asarray(w_q, dtype=np.int32)
    if x_i32.shape != w_i32.shape:
        raise ValueError(f"shape mismatch: {x_i32.shape} vs {w_i32.shape}")
    return np.int32(np.sum(x_i32 * w_i32, dtype=np.int64))


def dequantize_dot_acc(acc: int, x_scale: float, w_scale: float) -> float:
    """Convert an INT32 dot-product accumulator back to an FP32 approximation."""

    return float(acc) * float(x_scale) * float(w_scale)

