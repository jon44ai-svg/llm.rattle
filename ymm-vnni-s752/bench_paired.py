#!/usr/bin/env python3
"""s752 paired [VM host t1]: off(portable) vs ymm(forced AVX-VNNI)
vs auto(zmm), pp128/gen128 interleaved rotating order, gen_sha
asserted every run. Hypotheses in README.md (written first)."""
import hashlib, json, os, re, statistics, subprocess, sys
BIN = os.environ.get('BIN', '/tmp/s752-ymm/engine_residue')
MODEL = os.path.expanduser('~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf')
IDS = ','.join(open('engine-v20-residue/ids_pp128.txt').read().split())
MODES = {'off': ({}, ['--vnni', 'off']),
         'ymm': ({'RATTLE_VNNI_TIER': 'ymm'}, ['--vnni', 'all']),
         'auto': ({}, ['--vnni', 'auto'])}
def run(mode, gen=128):
    env = dict(os.environ); env.update(MODES[mode][0])
    r = subprocess.run(['taskset', '-c', '3', BIN, MODEL, '--ids', IDS,
                        '--gen', str(gen)] + MODES[mode][1],
                       capture_output=True, text=True, env=env, timeout=900)
    ids = [ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith('gen ')]
    sha = hashlib.sha256(','.join(ids).encode()).hexdigest()[:12]
    pp = float(re.search(r'prefill_tok_s=([\d.]+)', r.stdout).group(1))
    dec = float(re.search(r'decode_tok_s=([\d.]+)', r.stdout).group(1))
    banner = [ln for ln in r.stdout.splitlines() if ln.startswith('vnni ')]
    assert r.returncode == 0 and sha == '6f9867799d6f', (mode, r.returncode, sha, r.stdout[-300:], r.stderr[-300:])
    print(mode, 'pp', pp, 'dec', dec, 'sha', sha, banner, flush=True)
    return pp, dec
def paris(mode):
    env = dict(os.environ); env.update(MODES[mode][0])
    r = subprocess.run(['taskset', '-c', '3', BIN, MODEL] + MODES[mode][1],
                       capture_output=True, text=True, env=env, timeout=900)
    ok = 'Paris' in r.stdout
    print(mode, 'Paris', ok, flush=True); assert ok
print('host', [l.split(':')[1].strip() for l in open('/proc/cpuinfo') if 'model name' in l][:1],
      'loadavg', open('/proc/loadavg').read().strip(), flush=True)
for m in MODES: paris(m)
rows = []
orders = [['off','ymm','auto'],['ymm','auto','off'],['auto','off','ymm']]
for i in range(7):
    res = {m: run(m) for m in orders[i % 3]}
    row = {f'{a}/{b}': [res[a][0]/res[b][0], res[a][1]/res[b][1]]
           for a, b in [('ymm','off'),('ymm','auto'),('auto','off')]}
    row['abs'] = res; rows.append(row)
    print('round', i, {k: [round(x,4) for x in v] for k, v in row.items() if k != 'abs'}, flush=True)
print('loadavg', open('/proc/loadavg').read().strip())
out = {'label': '[VM EPYC-9D25 t1]', 'gen_sha': '6f9867799d6f', 'rounds': rows, 'median': {}}
for k in ['ymm/off','ymm/auto','auto/off']:
    out['median'][k] = [statistics.median([r[k][j] for r in rows]) for j in (0,1)]
    print(k, 'pp median %.4f range %.4f-%.4f | dec median %.4f range %.4f-%.4f' % (
        out['median'][k][0], min(r[k][0] for r in rows), max(r[k][0] for r in rows),
        out['median'][k][1], min(r[k][1] for r in rows), max(r[k][1] for r in rows)))
for m in MODES:
    print(m, 'abs med pp/dec', statistics.median([r['abs'][m][0] for r in rows]),
          statistics.median([r['abs'][m][1] for r in rows]))
json.dump(out, open('ymm-vnni-s752/results.json','w'), indent=1)
