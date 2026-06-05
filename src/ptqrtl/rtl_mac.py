from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .mem import write_memh_signed, write_memh_unsigned
from .pack import pack_int8_to_words
from .quant import dot_product_acc_int32


ROOT = Path(__file__).resolve().parents[2]


def _cocotb_env(vector_dir: Path, results_xml: Path) -> dict[str, str]:
    libpython = subprocess.check_output(["cocotb-config", "--libpython"], text=True).strip()
    python_bin = subprocess.check_output(["cocotb-config", "--python-bin"], text=True).strip()

    env = os.environ.copy()
    env["COCOTB_TOPLEVEL"] = "int8_mac8_stream"
    env["COCOTB_TEST_MODULES"] = "test_int8_mac8_stream"
    env["COCOTB_RESULTS_FILE"] = str(results_xml)
    env["LIBPYTHON_LOC"] = libpython
    env["PYGPI_PYTHON_BIN"] = python_bin
    env["PTQRTL_VECTOR_DIR"] = str(vector_dir)
    env["COCOTB_LOG_LEVEL"] = "ERROR"
    env["COCOTB_REDUCED_LOG_FMT"] = "1"
    env["PATH"] = os.pathsep.join([str(Path(libpython).parent), env.get("PATH", "")])
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(ROOT / "src"),
            str(ROOT / "tests" / "cocotb"),
            env.get("PYTHONPATH", ""),
        ]
    )
    return env


def _assert_cocotb_passed(results_xml: Path) -> None:
    if not results_xml.is_file():
        raise RuntimeError("cocotb did not produce a results XML file")

    root = ET.parse(results_xml).getroot()
    failure_nodes = root.findall(".//failure")
    error_nodes = root.findall(".//error")
    if failure_nodes or error_nodes:
        raise RuntimeError(
            f"cocotb failed: failures={len(failure_nodes)}, errors={len(error_nodes)}"
        )


def build_mac8_sim(build_dir: str | Path = "sim/cocotb_build/mac8_stream") -> Path:
    """Compile the MAC8 RTL and return the generated vvp path."""

    build_path = ROOT / build_dir
    build_path.mkdir(parents=True, exist_ok=True)
    vvp_file = build_path / "int8_mac8_stream.vvp"
    subprocess.run(
        [
            "iverilog",
            "-g2012",
            "-s",
            "int8_mac8_stream",
            "-o",
            str(vvp_file),
            str(ROOT / "rtl" / "int8_mac8_stream.sv"),
        ],
        check=True,
        cwd=ROOT,
    )
    return vvp_file


def export_mac8_call_vectors(
    x_q: np.ndarray,
    w_q: np.ndarray,
    vector_dir: str | Path,
    include_golden: bool = True,
) -> dict:
    """Export one packed MAC8 dot-product call for cocotb."""

    x = np.asarray(x_q, dtype=np.int8).reshape(-1)
    w = np.asarray(w_q, dtype=np.int8).reshape(-1)
    if x.shape != w.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {w.shape}")

    out_dir = Path(vector_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x_packed = pack_int8_to_words(x, lanes=8)
    w_packed = pack_int8_to_words(w, lanes=8)

    write_memh_unsigned(out_dir / "x_words.mem", x_packed.words, width_bits=64)
    write_memh_unsigned(out_dir / "w_words.mem", w_packed.words, width_bits=64)
    if include_golden:
        golden = int(dot_product_acc_int32(x, w))
        write_memh_signed(out_dir / "golden_acc.mem", np.asarray([golden]), width_bits=32)
    else:
        golden = None

    manifest = {
        "length": int(x.size),
        "lanes": 8,
        "word_bits": 64,
        "num_words": int(x_packed.words.size),
        "padded_length": x_packed.padded_length,
        "golden_acc_int32": golden,
        "packing": "int8x8_little_lane",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="ascii")
    return manifest


def run_mac8_dot_product(
    x_q: np.ndarray,
    w_q: np.ndarray,
    vector_dir: str | Path = "artifacts/runtime/mac8_call",
    build_dir: str | Path = "sim/cocotb_build/mac8_stream",
    results_xml: str | Path = "sim/outputs/cocotb_mac8_runtime.xml",
    rebuild: bool = False,
    verbose: bool = False,
) -> int:
    """Run one signed INT8 dot product on the MAC8 RTL and return acc_out."""

    vector_path = ROOT / vector_dir
    export_mac8_call_vectors(x_q, w_q, vector_path, include_golden=True)

    vvp_file = ROOT / build_dir / "int8_mac8_stream.vvp"
    if rebuild or not vvp_file.is_file():
        vvp_file = build_mac8_sim(build_dir)

    output_dir = ROOT / "sim" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = ROOT / results_xml
    if results_path.exists():
        results_path.unlink()

    lib_dir = subprocess.check_output(["cocotb-config", "--lib-dir"], text=True).strip()
    lib_name = subprocess.check_output(
        ["cocotb-config", "--lib-name", "vpi", "icarus"], text=True
    ).strip()

    try:
        subprocess.run(
            ["vvp", "-M", lib_dir, "-m", lib_name, str(vvp_file)],
            check=True,
            cwd=ROOT,
            env=_cocotb_env(vector_path, results_path),
            capture_output=not verbose,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        if exc.stdout:
            print(exc.stdout)
        if exc.stderr:
            print(exc.stderr)
        raise
    _assert_cocotb_passed(results_path)

    return int((vector_path / "rtl_acc.txt").read_text(encoding="ascii").strip())
