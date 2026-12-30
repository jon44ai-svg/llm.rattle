**bench-fair6-rebaseline-s717** [VM EPYC-9D64 t1] (baseline `C_ggml`)

| shape | target | median | paired ratio | verdict |
|---|---|---:|---:|---|
| pp128-pp | A_kvauto | 65.31 | 0.5270x | info |
| pp128-pp | B_v19 | 61.49 | 0.4952x | info |
| pp128-pp | C_ggml | 124.2 | — | — |
| pp128-pp | C_ggml__aa | 124.3 | 1.0027x | — |
| pp128-tg | A_kvauto | 29.47 | 0.7482x | info |
| pp128-tg | B_v19 | 28.96 | 0.7401x | info |
| pp128-tg | C_ggml | 39.39 | — | — |
| pp128-tg | C_ggml__aa | 39.45 | 0.9719x | — |
