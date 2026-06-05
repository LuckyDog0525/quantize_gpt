# RTL Next-Token Demo

The current next-token demo is a hybrid GPT-2 flow.

## What Python Does

- loads GPT-2 or a GPT-2-compatible checkpoint
- tokenizes the prompt
- runs the Transformer body to produce the last hidden state
- quantizes the hidden vector to INT8
- quantizes selected `lm_head` candidate rows to INT8
- calls the RTL MAC8 accelerator through cocotb
- dequantizes RTL accumulators and selects the best candidate token

## What RTL Does

For each candidate token, RTL computes:

```text
acc = sum_i int8(hidden[i]) * int8(lm_head_weight[token_id][i])
```

The input stream is packed as:

```text
x_word[63:0] = 8 hidden INT8 values
w_word[63:0] = 8 weight INT8 values
```

## Current Limitation

This is not full-vocabulary GPT-2 decoding yet. It is a controlled integration
step that proves Python can hand off GPT-style multiplication work to
SystemVerilog and receive the result back.

The next extension is a matrix-vector engine that can score many output rows in
one RTL simulation.

