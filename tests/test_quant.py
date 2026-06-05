import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ptqrtl.quant import dot_product_acc_int32, symmetric_quantize
from ptqrtl.pack import pack_int8_to_words, unpack_words_to_int8


def test_symmetric_quantize_uses_signed_int8_range():
    result = symmetric_quantize(np.array([-2.0, 0.0, 2.0], dtype=np.float32))

    assert result.scale == 2.0 / 127.0
    assert result.zero_point == 0
    assert result.q.tolist() == [-127, 0, 127]


def test_dot_product_acc_int32():
    x = np.array([1, -2, 3], dtype=np.int8)
    w = np.array([4, 5, -6], dtype=np.int8)

    assert int(dot_product_acc_int32(x, w)) == -24


def test_pack_int8_to_words_round_trip():
    values = np.array([1, -1, 127, -128, 0, 2, -3, 4, 5], dtype=np.int8)
    packed = pack_int8_to_words(values)
    unpacked = unpack_words_to_int8(packed.words, original_length=len(values))

    assert unpacked.tolist() == values.tolist()
