from __future__ import annotations

from pathlib import Path

import numpy as np


def _twos_complement_hex(value: int, width_bits: int) -> str:
    mask = (1 << width_bits) - 1
    width_hex = width_bits // 4
    return f"{int(value) & mask:0{width_hex}x}"


def write_memh_signed(path: str | Path, values: np.ndarray, width_bits: int) -> None:
    """Write signed integer values as one hex word per line for $readmemh."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    flat = np.asarray(values).reshape(-1)
    with out.open("w", encoding="ascii") as f:
        for value in flat:
            f.write(_twos_complement_hex(int(value), width_bits) + "\n")


def write_memh_unsigned(path: str | Path, values: np.ndarray, width_bits: int) -> None:
    """Write unsigned integer values as one hex word per line for $readmemh."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    width_hex = width_bits // 4
    mask = (1 << width_bits) - 1
    flat = np.asarray(values).reshape(-1)
    with out.open("w", encoding="ascii") as f:
        for value in flat:
            f.write(f"{int(value) & mask:0{width_hex}x}\n")


def read_memh_signed(path: str | Path, width_bits: int, dtype=np.int32) -> np.ndarray:
    """Read a signed two's-complement memh file."""

    values = []
    sign_bit = 1 << (width_bits - 1)
    full = 1 << width_bits
    with Path(path).open("r", encoding="ascii") as f:
        for line in f:
            token = line.strip()
            if not token:
                continue
            raw = int(token, 16)
            if raw & sign_bit:
                raw -= full
            values.append(raw)
    return np.asarray(values, dtype=dtype)
