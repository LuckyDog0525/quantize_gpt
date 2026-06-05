from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ptqrtl.gpt2_export import export_gpt2_layer_weight_int8


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize and export one GPT-2 layer weight.")
    parser.add_argument("--model-name", default="gpt2")
    parser.add_argument("--layer-name", default="transformer.h.0.mlp.c_fc")
    parser.add_argument("--output-dir", default="artifacts/quantized/gpt2_int8/layers")
    parser.add_argument("--force", action="store_true", help="Rebuild even if cached files exist.")
    args = parser.parse_args()

    manifest = export_gpt2_layer_weight_int8(
        layer_name=args.layer_name,
        model_name=args.model_name,
        output_dir=args.output_dir,
        force=args.force,
    )
    print("Exported GPT-2 layer weight")
    print(f"  layer: {manifest['layer_name']}")
    print(f"  shape: {manifest['shape']}")
    print(f"  num_words: {manifest['num_words']}")
    print(f"  cache_hit: {manifest.get('cache_hit', False)}")
    print(f"  output: {Path(manifest['files']['weight_words_mem']).parent}")


if __name__ == "__main__":
    main()
