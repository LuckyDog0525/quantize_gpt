from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare RTL dot-product output.")
    parser.add_argument("--manifest", default="artifacts/vectors/dot_product/manifest.json")
    parser.add_argument("--rtl-output", default="sim/outputs/dot_product_out.txt")
    args = parser.parse_args()

    with Path(args.manifest).open("r", encoding="ascii") as f:
        manifest = json.load(f)

    rtl_text = Path(args.rtl_output).read_text(encoding="ascii").strip()
    rtl_acc = int(rtl_text)
    golden = int(manifest["golden_acc_int32"])

    if rtl_acc != golden:
        raise SystemExit(f"FAIL: rtl_acc={rtl_acc}, golden={golden}")

    print(f"PASS: rtl_acc={rtl_acc}, golden={golden}")


if __name__ == "__main__":
    main()

