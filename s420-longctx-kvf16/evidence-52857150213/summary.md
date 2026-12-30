**s420-longctx-kvf16** [GH Actions EPYC-7763 t1] (baseline `f32`)

| shape | target | median | paired ratio | verdict |
|---|---|---:|---:|---|
| ctx4096-tg | f32 | 9.88 | — | — |
| ctx4096-tg | f16 | 7.775 | 0.7879x | info |
| ctx4096-tg | f32__aa | 9.895 | 1.0015x | — |
