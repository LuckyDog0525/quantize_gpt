# Data Flow

This project separates the Python quantization side from the RTL execution side.

## Python Side

Python owns floating-point data and quantization metadata.

```text
FP32 x, FP32 w
  -> compute x_scale, w_scale
  -> quantize to signed INT8
  -> compute golden INT32 accumulator
  -> export .mem files and manifest.json
```

The RTL does not receive FP32 values. It receives integer data that Python has
already prepared.

## RTL Side

SystemVerilog owns integer arithmetic.

```text
signed INT8 x
signed INT8 w
  -> multiply to signed INT16
  -> accumulate into signed INT32
```

The first verification target is `acc_int32 = sum(x_int8[i] * w_int8[i])`.

## Testbench Side

The testbench connects exported files to the RTL module.

```text
$readmemh("x.mem", x_mem)
$readmemh("w.mem", w_mem)
$readmemh("golden_acc.mem", golden_mem)
```

It then compares `acc_out` from the RTL against the Python golden value.

## Later Extension

For a real GPT-2 layer, the same flow becomes:

```text
GPT-2 FP32 weight/input activation
  -> INT8 quantization
  -> matrix/vector .mem export
  -> RTL linear engine
  -> Python fixed-point golden comparison
```

