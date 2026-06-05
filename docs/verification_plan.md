# Verification Plan

## Stage 1: Toy Dot Product

Goal: verify signed INT8 multiply and signed INT32 accumulation.

Inputs:

- `x.mem`
- `w.mem`
- `golden_acc.mem`

Pass condition:

- RTL `acc_out` equals Python `golden_acc_int32`.

## Stage 2: Matrix-Vector Linear Layer

Goal: verify `y[j] = sum_i x[i] * W[j][i]`.

Inputs:

- `x.mem`
- `w.mem`
- `golden_y.mem`
- `manifest.json`

Pass condition:

- Every RTL output channel equals the Python golden accumulator.

## Stage 3: Requantization

Goal: convert INT32 accumulator output back to INT8 using fixed-point multiplier
and shift.

Pass condition:

- RTL requantized INT8 output equals the Python fixed-point reference.

## Stage 4: GPT-2 Layer Vector

Goal: export one real GPT-2 linear/Conv1D layer input and weight tensor.

Pass condition:

- RTL layer output matches the Python fixed-point golden output.

