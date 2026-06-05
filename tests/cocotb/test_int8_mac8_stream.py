from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ptqrtl.mem import read_memh_signed


def _read_words(path: Path) -> list[int]:
    words = []
    for line in path.read_text(encoding="ascii").splitlines():
        token = line.strip()
        if token:
            words.append(int(token, 16))
    return words


def _read_golden(path: Path) -> int | None:
    if not path.is_file():
        return None
    return int(read_memh_signed(path, width_bits=32)[0])


@cocotb.test()
async def mac8_stream_matches_python_golden(dut):
    """Drive 64-bit packed INT8 words into the RTL and compare acc_out."""

    vectors_dir = Path(
        os.environ.get("PTQRTL_VECTOR_DIR", ROOT / "artifacts" / "vectors" / "mac8_stream")
    )
    manifest = json.loads((vectors_dir / "manifest.json").read_text(encoding="ascii"))
    x_words = _read_words(vectors_dir / "x_words.mem")
    w_words = _read_words(vectors_dir / "w_words.mem")
    golden = _read_golden(vectors_dir / "golden_acc.mem")

    assert len(x_words) == manifest["num_words"]
    assert len(w_words) == manifest["num_words"]

    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.start.value = 0
    dut.valid.value = 0
    dut.last.value = 0
    dut.x_word.value = 0
    dut.w_word.value = 0

    for _ in range(3):
        await RisingEdge(dut.clk)

    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    for index, (x_word, w_word) in enumerate(zip(x_words, w_words)):
        dut.valid.value = 1
        dut.last.value = int(index == len(x_words) - 1)
        dut.x_word.value = x_word
        dut.w_word.value = w_word
        await RisingEdge(dut.clk)

    dut.valid.value = 0
    dut.last.value = 0
    dut.x_word.value = 0
    dut.w_word.value = 0

    await Timer(1, unit="ns")
    assert int(dut.done.value) == 1
    rtl_acc = int(dut.acc_out.value.to_signed())
    (vectors_dir / "rtl_acc.txt").write_text(f"{rtl_acc}\n", encoding="ascii")

    if golden is not None:
        assert rtl_acc == golden
