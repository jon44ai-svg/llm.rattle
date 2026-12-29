#!/usr/bin/env python3
"""s714 deterministic attn-lane pricing from s699 shares.
No bench: Amdahl arithmetic + op counts at shipped shapes."""
import json

# s699 [VM t1 contended, pooled n=16, shares only]
PP_ATTN, DEC_ATTN = 0.0990, 0.1053
LAYERS, NQ, NKV, D = 28, 16, 8, 128

out = {"s699_shares": {"pp128_attn": PP_ATTN, "decode_attn": DEC_ATTN},
       "amdahl": {}, "cut_needed": {}, "op_counts": {}}
for name, share in [("pp128", PP_ATTN), ("decode", DEC_ATTN)]:
    out["amdahl"][name] = {
        f"cut_{int(c*100)}pct": round(1 / (1 - share * c), 4)
        for c in (0.10, 0.20, 0.30, 0.50, 1.00)}
    out["cut_needed"][name] = {
        f"gate_{g}": round((1 - 1 / g) / share, 4)
        for g in (1.02, 1.05)}

# exp counts: 1 per (layer, q head, s)
# pp128: sum_t (t+1) = 8256 per head-layer
pp_exp = LAYERS * NQ * sum(range(1, 129))
# decode gen128: pos 128..255, mean s count 192.5/token
dec_exp_per_tok = LAYERS * NQ * 192.5
# KV bytes read (pair-shared: once per kv head): K+V f32
pp_kv_bytes = LAYERS * NKV * sum(range(1, 129)) * D * 4 * 2
dec_kv_bytes_tok = LAYERS * NKV * 192.5 * D * 4 * 2
out["op_counts"] = {
    "pp128_scalar_exps": pp_exp,
    "decode_scalar_exps_per_token": dec_exp_per_tok,
    "pp128_kv_bytes_read_pair_shared": pp_kv_bytes,
    "decode_kv_bytes_read_per_token_pair_shared": dec_kv_bytes_tok,
    "s567_kvouter_bound_pp128": "attn effect <=3pct (s464 micro) "
    "=> pp <= %.4f" % (1 / (1 - PP_ATTN * 0.03)),
    "s607_denom_fuse_bound": "+0.1-0.5% pp priced s607, bundle-only",
}
print(json.dumps(out, indent=2))
