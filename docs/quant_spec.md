# Quantization Spec

The initial prototype uses signed symmetric INT8 quantization.

## Quantization

For an FP32 tensor `x`:

```text
qmax = 127
scale = max(abs(x)) / qmax
x_int8 = clamp(round(x / scale), -127, 127)
zero_point = 0
```

The value `-128` is not used by the quantizer.

## Dot Product

The RTL computes:

```text
acc_int32 = sum_i int32(x_int8[i]) * int32(w_int8[i])
```

The approximate FP32 value is:

```text
y_fp32_approx = acc_int32 * x_scale * w_scale
```

The first RTL target only verifies `acc_int32`.

