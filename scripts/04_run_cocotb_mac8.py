from __future__ import annotations

import sys
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ptqrtl.rtl_mac import _assert_cocotb_passed, _cocotb_env, build_mac8_sim


def main() -> None:
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "03_export_mac8_stream_vectors.py"),
            "--config",
            str(ROOT / "configs" / "mac8_stream_int8.json"),
        ],
        check=True,
        cwd=ROOT,
    )

    output_dir = ROOT / "sim" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    vvp_file = build_mac8_sim()
    results_xml = output_dir / "cocotb_mac8_results.xml"
    if results_xml.exists():
        results_xml.unlink()

    lib_dir = subprocess.check_output(["cocotb-config", "--lib-dir"], text=True).strip()
    lib_name = subprocess.check_output(
        ["cocotb-config", "--lib-name", "vpi", "icarus"], text=True
    ).strip()
    subprocess.run(
        ["vvp", "-M", lib_dir, "-m", lib_name, str(vvp_file)],
        check=True,
        cwd=ROOT,
        env=_cocotb_env(ROOT / "artifacts" / "vectors" / "mac8_stream", results_xml),
    )
    _assert_cocotb_passed(results_xml)


if __name__ == "__main__":
    main()
