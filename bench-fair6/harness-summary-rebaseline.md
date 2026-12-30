**bench-fair6-rebaseline-s717** [VM EPYC-9D64 t1] (baseline `C_ggml`)

| shape | target | median | paired ratio | verdict |
|---|---|---:|---:|---|
| pp128-pp | A_kvauto | 66.99 | 0.5552x | info |
| pp128-pp | B_v19 | 60.62 | 0.5220x | info |
| pp128-pp | C_ggml | 124 | — | — |
| pp128-pp | C_ggml__aa | 123.5 | 1.0000x | — |
| pp128-tg | A_kvauto | 31.26 | 0.7870x | info |
| pp128-tg | B_v19 | 30.99 | 0.8138x | info |
| pp128-tg | C_ggml | 38.79 | — | — |
| pp128-tg | C_ggml__aa | 40.12 | 1.0413x | — |
