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

