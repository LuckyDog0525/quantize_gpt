# UROP GPT-2 PTQ RTL Prototype

This project is a simulation-first scaffold for studying post-training
quantization and RTL verification without an FPGA board.

The initial target is intentionally small:

1. Generate FP32 vectors in Python.
2. Quantize them to signed INT8.
3. Export `.mem` files for a SystemVerilog testbench.
4. Compute a Python golden INT32 dot-product result.
5. Run RTL simulation and compare the RTL output against the golden result.

Once this path is understood, the same interface can be extended from a toy dot
product to GPT-2 linear layers.

## Directory Layout

```text
configs/                 Experiment configuration files.
src/ptqrtl/              Reusable Python quantization/export code.
scripts/                 Reproducible command-line entry points.
artifacts/               Generated vectors, reports, and checkpoints.
rtl/                     Synthesizable SystemVerilog modules.
tb/                      SystemVerilog testbenches.
sim/                     Simulator runner scripts and outputs.
docs/                    Design notes and verification documents.
tests/                   Python unit tests.
notebooks/               Optional notebooks and exploratory work.
```

Existing files such as `UROP.pdf` and `PTQ_GPT2.ipynb` are left in the project
root for now.

## Quick Start

Generate INT8 dot-product vectors:

```powershell
python scripts/01_export_dot_product_vectors.py --config configs/dot_product_int8.json
```

If Icarus Verilog is installed, run the RTL simulation:

```powershell
powershell -ExecutionPolicy Bypass -File sim/run_iverilog.ps1
```

Run the Python-driven cocotb co-simulation for the 64-bit packed MAC8
accelerator:

```powershell
py -3.13 scripts/04_run_cocotb_mac8.py
```

Optional GPT-2 layer weight export requires PyTorch and Transformers:

```powershell
py -3.13 -m pip install -r requirements-gpt2.txt
py -3.13 scripts/05_export_gpt2_layer_weight.py --layer-name transformer.h.0.mlp.c_fc
```

The GPT-2 export script caches quantized artifacts under
`artifacts/quantized/gpt2_int8/layers/`. If the layer manifest and packed weight
file already exist, it skips quantization. Use `--force` to rebuild.

Run Python tests:

```powershell
python -m pytest tests
```

## Data Flow

```text
Python FP32 data
  -> symmetric INT8 quantization
  -> x.mem / w.mem / golden_acc.mem / manifest.json
  -> SystemVerilog testbench reads .mem files
  -> RTL computes signed INT8 dot product with INT32 accumulation
  -> testbench compares RTL acc_out against golden_acc.mem
```

The newer co-simulation path uses a more realistic accelerator interface:

```text
Python FP32 data
  -> signed INT8 quantization
  -> pack eight INT8 values into each 64-bit word
  -> cocotb drives start/valid/last/x_word/w_word
  -> RTL MAC8 engine accumulates INT8 products into INT32
  -> cocotb reads acc_out directly and compares with Python golden
```

The intended GPT-2 path is:

```text
Python loads or builds cached INT8 GPT-2 weights
  -> Python controls token generation and non-linear Transformer operations
  -> quantized linear work is packed into 64-bit INT8 words
  -> RTL MAC/linear accelerator computes INT32 results
  -> Python receives RTL results and continues inference
```

Run a first next-token demo where selected `lm_head` candidate dot-products are
computed by the SystemVerilog MAC8 accelerator:

```powershell
py -3.13 scripts/06_generate_next_token_rtl_lm_head.py
```

The script prompts for input text, then prints both an FP32 GPT result and a
quantized+RTL result. For non-interactive use:

```powershell
py -3.13 scripts/06_generate_next_token_rtl_lm_head.py --prompt "The meaning of life is"
```

For the fast tiny checkpoint, use:

```powershell
py -3.13 scripts/06_generate_next_token_rtl_lm_head.py `
  --model-name sshleifer/tiny-gpt2 `
  --prompt "The meaning of life is"
```

This script currently scores a limited candidate set, not the full 50,257-token
vocabulary. Python still runs the Transformer body; RTL is used for the selected
`hidden dot lm_head_weight[token]` multiplications.
