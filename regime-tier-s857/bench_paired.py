#!/usr/bin/env python3
"""s857 paired forced-tier [VM host t1]: ymm vs zmm (phase 1),
regime vs zmm (phase 2, only if flag implemented). pp128/gen256
interleaved rotating order, gen_sha asserted every run.
Usage: bench_paired.py ymm zmm 9 results.json"""
import hashlib, json, os, re, statistics, subprocess, sys
BIN = os.environ.get('BIN', '/tmp/s857-regime/engine_residue')
MODEL = os.path.expanduser('~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf')
IDS = ','.join(open('engine-v20-residue/ids_pp128.txt').read().split())
A, B, ROUNDS, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
def run(mode):
    env = dict(os.environ); env['RATTLE_VNNI_TIER'] = mode
    r = subprocess.run(['taskset', '-c', '3', BIN, MODEL, '--ids', IDS,
                        '--gen', '256', '--vnni', 'all'],
                       capture_output=True, text=True, env=env, timeout=900)
    ids = [ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith('gen ')]
    sha = hashlib.sha256(','.join(ids).encode()).hexdigest()[:12]
    pp = float(re.search(r'prefill_tok_s=([\d.]+)', r.stdout).group(1))
    dec = float(re.search(r'decode_tok_s=([\d.]+)', r.stdout).group(1))
    assert r.returncode == 0, (mode, r.returncode, sha, r.stdout[-300:], r.stderr[-300:])
    print(mode, 'pp', pp, 'dec', dec, 'sha', sha, flush=True)
    return pp, dec, sha
def paris(mode):
    env = dict(os.environ); env['RATTLE_VNNI_TIER'] = mode
    r = subprocess.run(['taskset', '-c', '3', BIN, MODEL, '--vnni', 'all'],
                       capture_output=True, text=True, env=env, timeout=900)
    ok = 'Paris' in r.stdout
    print(mode, 'Paris', ok, flush=True); assert ok
print('host', [l.split(':')[1].strip() for l in open('/proc/cpuinfo') if 'model name' in l][:1],
      'loadavg', open('/proc/loadavg').read().strip(), flush=True)
for m in (A, B): paris(m)
rows = []
for i in range(ROUNDS):
    order = [A, B] if i % 2 == 0 else [B, A]
    res = {m: run(m) for m in order}
    assert res[A][2] == res[B][2], ('sha mismatch', res)
    row = {'ratio': [res[A][0]/res[B][0], res[A][1]/res[B][1]], 'abs': res}
    rows.append(row)
    print('round', i, f'{A}/{B}', [round(x, 4) for x in row['ratio']], flush=True)
print('loadavg', open('/proc/loadavg').read().strip())
med = [statistics.median([r['ratio'][j] for r in rows]) for j in (0, 1)]
for j, name in enumerate(('pp', 'dec')):
    vals = [r['ratio'][j] for r in rows]
    print(f'{A}/{B} {name} median {med[j]:.4f} range {min(vals):.4f}-{max(vals):.4f} '
          f'wins {sum(v > 1 for v in vals)}/{len(vals)}')
for m in (A, B):
    print(m, 'abs med pp/dec', statistics.median([r['abs'][m][0] for r in rows]),
          statistics.median([r['abs'][m][1] for r in rows]))
json.dump({'label': '[VM EPYC-9D25 t1]', 'gen_sha_gen256': rows[0]['abs'][A][2],
           'pair': f'{A}/{B}', 'rounds': rows, 'median': med},
          open(OUT, 'w'), indent=1)
