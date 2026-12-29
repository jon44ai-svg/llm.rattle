# Reference kernel contracts (s40-s47, s50; matvec in matvec.py)

Python references in `elementwise.py` / `matvec.py`, tests in `test_*.py`
(`python3 -I kernels/ref/test_elementwise.py`, `... test_matvec.py`).
Not Rattle code: these are the behaviour a Rattle port must match. f32
throughout, unfused multiply-add, sequential accumulation. u = 2^-24.

## RMSNorm (s41, s42) — draft contract for the Rattle proof

```
fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32>
  requires: len x == len w, len x > 0, eps > 0, all x, w finite,
            sum x^2 finite in f32 (|x_i| <= 1.8e19 / sqrt(n) suffices)
  ensures:  len y == len x
            |y_i - y*_i| <= (gamma_n / 2 + 6u) * |y*_i|,
            y*_i = x_i * w_i / sqrt(mean(x^2) + eps) (exact reals),
            gamma_n = n*u / (1 - n*u)
  exact:    x == 0  ->  y == 0 (no NaN)
            sign(y_i) == sign(x_i) * sign(w_i)
```

Measured: rel err <= 6.6e-7 for n <= 2048 over x scales 1e-3..1e3, inside the
bound (gamma_2048/2 = 6.1e-5 is loose; it is the provable one). Paper proof
merged s705 (`proof-rmsnorm/PROOF.md`, not machine-checked): bound proved
under added requires that every intermediate is normal-or-zero — draft
requires alone is false (x=[2], w=[2e38]: fl(x*w)=inf, y* finite; PROOF.md
3.3). Machine-check blocked on f32 spec lemmas (PROOF.md section 6).
QK-norm is the same kernel per head over head_dim (`rmsnorm_heads_f32`).

## Others

| id | kernel | contract checked by tests |
|---|---|---|
| s40 | `dot_f32`, `axpy_f32` | dot within gamma_n * sum\|a_i b_i\| of exact; axpy = f32(y + f32(a x)) |
| s43 | `rope_table` | freq_i = theta^(-2i/D), angle in f64, stored f32; pos 0 -> (1, 0) |
| s44 | `rope_apply_f32` | NeoX pairs (i, i+D/2); norm preserving; q.k depends only on m-n |
| s45 | `softmax_f32` | max-subtracted; -inf -> 0; all -inf and NaN rejected; abs err <= 1e-6 |
| s46 | `silu_f32` | z/(1+exp(-z)); <= 4 ulp for \|z\| < 80 (numpy exp); z < -88.7 -> -0.0; never NaN |
| s47 | `residual_add_f32` | bitwise IEEE f32 add |
| s50 | `argmax_greedy` | lowest index of max; NaN is an error |

s46 note: the bound is for the libm-quality exp numpy uses. A Rattle kernel
with a polynomial exp must be measured with the same test harness.
