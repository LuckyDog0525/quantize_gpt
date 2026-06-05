from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PackedInt8Words:
    """Packed INT8 stream.

    Each 64-bit word contains eight signed INT8 values. Lane 0 is stored in the
    least significant byte, lane 7 in the most significant byte.
    """

    words: np.ndarray
    original_length: int
    padded_length: int
    lanes: int


def pack_int8_to_words(values: np.ndarray, lanes: int = 8) -> PackedInt8Words:
    """Pack signed INT8 values into unsigned 64-bit words."""

    if lanes != 8:
        raise ValueError("Only 8 lanes are currently supported for 64-bit words")

    q = np.asarray(values, dtype=np.int8).reshape(-1)
    original_length = int(q.size)
    padded_length = int(((original_length + lanes - 1) // lanes) * lanes)
    if padded_length != original_length:
        q = np.pad(q, (0, padded_length - original_length), mode="constant")

    words = []
    for start in range(0, padded_length, lanes):
        word = 0
        for lane, value in enumerate(q[start : start + lanes]):
            byte = int(value) & 0xFF
            word |= byte << (8 * lane)
        words.append(word)

    return PackedInt8Words(
        words=np.asarray(words, dtype=np.uint64),
        original_length=original_length,
        padded_length=padded_length,
        lanes=lanes,
    )


def unpack_words_to_int8(words: np.ndarray, original_length: int | None = None) -> np.ndarray:
    """Unpack 64-bit words back to signed INT8 values."""

    unpacked = []
    for word in np.asarray(words, dtype=np.uint64).reshape(-1):
        raw_word = int(word)
        for lane in range(8):
            byte = (raw_word >> (8 * lane)) & 0xFF
            if byte >= 128:
                byte -= 256
            unpacked.append(byte)

    arr = np.asarray(unpacked, dtype=np.int8)
    if original_length is not None:
        arr = arr[:original_length]
    return arr

