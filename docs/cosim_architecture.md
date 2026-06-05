# Co-Simulation Architecture

The intended architecture is a Python-controlled GPT-2 inference flow with RTL
handling quantized linear arithmetic.

## Runtime Split

Python remains responsible for:

- tokenizer and prompt handling
- GPT-2 control flow
- activation quantization
- layernorm, residual, softmax, and sampling at first
- quantized parameter cache management

RTL is responsible for:

- signed INT8 multiply
- 8-lane parallel MAC per 64-bit input word
- signed INT32 accumulation
- returning one dot-product result

## MAC8 Streaming Interface

```text
start: begin a new dot product and clear the accumulator
valid: x_word/w_word contain useful data
last: current word is the final word for this dot product
done: acc_out is valid

x_word[63:0] = eight signed INT8 activation values
w_word[63:0] = eight signed INT8 weight values
```

Lane mapping:

```text
lane 0 -> bits [7:0]
lane 1 -> bits [15:8]
...
lane 7 -> bits [63:56]
```

## Current Verified Path

```text
Python FP32 vectors
  -> signed INT8 quantization
  -> pack eight INT8 values into one 64-bit word
  -> cocotb drives RTL cycle by cycle
  -> RTL returns INT32 accumulator
  -> cocotb compares against Python golden
```

## Next Extension

The next hardware block should compute a matrix-vector layer:

```text
y[j] = sum_i x[i] * W[j][i]
```

The MAC8 block becomes the inner dot-product engine for each output channel.

