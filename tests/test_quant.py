import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ptqrtl.quant import dot_product_acc_int32, symmetric_quantize


def test_symmetric_quantize_uses_signed_int8_range():
    result = symmetric_quantize(np.array([-2.0, 0.0, 2.0], dtype=np.float32))

    assert result.scale == 2.0 / 127.0
    assert result.zero_point == 0
    assert result.q.tolist() == [-127, 0, 127]


def test_dot_product_acc_int32():
    x = np.array([1, -2, 3], dtype=np.int8)
    w = np.array([4, 5, -6], dtype=np.int8)

    assert int(dot_product_acc_int32(x, w)) == -24

