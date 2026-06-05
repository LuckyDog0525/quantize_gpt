from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ptqrtl.export import export_dot_product_vectors


def main() -> None:
    parser = argparse.ArgumentParser(description="Export INT8 dot-product RTL vectors.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "dot_product_int8.json"),
        help="Path to a JSON config file.",
    )
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="ascii") as f:
        config = json.load(f)

    manifest = export_dot_product_vectors(config)
    print("Exported dot-product vectors")
    print(f"  length: {manifest['length']}")
    print(f"  golden_acc_int32: {manifest['golden_acc_int32']}")
    print(f"  output_dir: {Path(manifest['files']['x_mem']).parent}")


if __name__ == "__main__":
    main()

