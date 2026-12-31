#!/usr/bin/env python3
"""Runner-side Runpod controller for .github/workflows/runpod-bench.yml.

Stdlib only. Talks to the Runpod REST v2 API (https://api.runpod.io/v2)
with the RUNPOD_API_KEY environment variable (a GitHub secret; never
written to disk, never printed). Every subcommand that can spend money
is bounded:

  create  - creates ONE CPU pod whose container main process is
            `sleep <self_destruct_s>` with restarts NEVER +
            terminateOnExit, plus stopAt, so the pod ends itself even
            if GitHub never calls delete. Refuses if the returned
            hourly cost exceeds --max-hourly (and deletes the pod).
  wait    - waits for RUNNING and a working exec.
  start   - starts the pod-side bench detached (nohup), returns at once.
  poll    - polls the pod-side status file until done or --deadline-s.
  fetch   - downloads /root/out.tgz in base64 chunks, sha256-checked.
  delete  - deletes the pod by id file AND by name scan; confirms 404.

Usage is driven by the workflow; see bench-runpod/README.md.
"""
import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

API = "https://api.runpod.io/v2"
# Tests point this at a local mock (bench-runpod/test_runpod_bench.py);
# only a loopback http URL may replace the real API.
if os.environ.get("RUNPOD_API_BASE", "").startswith("http://127.0.0.1:"):
    API = os.environ["RUNPOD_API_BASE"]
IMAGE = "runpod/base:3.1.1-ubuntu2404"  # same image as the 2026-12-27 probes
OUT_DIR = "/root/out"


def log(msg):
    print(f"[runpod_ctl {dt.datetime.now(dt.timezone.utc):%H:%M:%SZ}] {msg}",
          flush=True)


def api(method, path, body=None, idem=None, ok=(200, 201, 204),
        retries=6, allow=()):
    """One REST call with backoff on 429/5xx. Returns (status, json|None).

    Statuses in `allow` are returned to the caller instead of raising.
    """
    key = os.environ.get("RUNPOD_API_KEY", "")
    if not key:
        sys.exit("RUNPOD_API_KEY is not set (add it as a repository secret)")
    data = json.dumps(body).encode() if body is not None else None
    for attempt in range(retries):
        req = urllib.request.Request(API + path, data=data, method=method)
        req.add_header("Authorization", f"Bearer {key}")
        req.add_header("Accept", "application/json")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if idem:
            req.add_header("Idempotency-Key", idem)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                payload = json.loads(raw) if raw else None
            except ValueError:
                payload = {"raw": raw[:500].decode(errors="replace")}
            if e.code in allow:
                return e.code, payload
            if e.code == 429 or e.code >= 500:
                wait = int(e.headers.get("Retry-After") or 0) or min(60, 5 * 2 ** attempt)
                log(f"{method} {path} -> {e.code}, retry in {wait}s")
                time.sleep(wait)
                continue
            raise SystemExit(f"{method} {path} -> HTTP {e.code}: {payload}")
        except (urllib.error.URLError, TimeoutError) as e:
            wait = min(60, 5 * 2 ** attempt)
            log(f"{method} {path} -> {e!r}, retry in {wait}s")
            time.sleep(wait)
    raise SystemExit(f"{method} {path}: gave up after {retries} attempts")


def pod_exec(pod_id, command, timeout=20, allow_busy=True,
             busy_deadline_s=None):
    """Run argv in the pod; returns the exec result dict.

    409 (container starting) and 503 (host not updated) are retried:
    12 attempts by default, or until busy_deadline_s (seconds from
    now) when the caller owns a longer wait budget. Run 53055307587
    (2027-01-01): container start outlasted the fixed 12 retries
    (~2 min) while `wait --timeout-s 600` still had budget, and the
    $1 final pod died before its sequence started.
    """
    deadline = (time.time() + busy_deadline_s
                if busy_deadline_s is not None else None)
    attempt = 0
    while True:
        attempt += 1
        st, res = api("POST", f"/pods/{pod_id}/exec",
                      {"command": command, "timeoutSeconds": timeout},
                      allow=(409, 503) if allow_busy else ())
        if st in (409, 503):
            if deadline is None and attempt >= 12:
                break
            if deadline is not None and time.time() + 10 > deadline:
                break
            log(f"exec -> {st} ({(res or {}).get('detail', '')}), retry in 10s")
            time.sleep(10)
            continue
        return res
    raise SystemExit(f"exec: pod never accepted commands "
                     f"(409/503 x{attempt})")


def write_github_output(**kv):
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as f:
            for k, v in kv.items():
                f.write(f"{k}={v}\n")


def cmd_create(a):
    now = dt.datetime.now(dt.timezone.utc)
    stop_at = (now + dt.timedelta(seconds=a.self_destruct_s + 300)).replace(microsecond=0)
    body = {
        "name": a.name,
        "image": IMAGE,
        "cloud": "SECURE",
        "cpu": {"id": a.cpu, "vcpuCount": a.vcpu},
        "disk": a.disk,
        # Main process = the self-destruct timer. When sleep ends, the
        # container exits, is never restarted, and the pod terminates.
        "entrypoint": ["/bin/sh", "-c"],
        "cmd": [f"sleep {a.self_destruct_s}"],
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
        # Second backstop: stop (not delete) a little after the timer.
        "stopAt": stop_at.isoformat().replace("+00:00", "Z"),
        "env": {"RATTLE_BENCH_RUN": a.name},
    }
    if a.data_center:
        body["dataCenterIds"] = [a.data_center]
    log(f"creating pod {a.name}: {a.cpu} x{a.vcpu} vCPU, disk {a.disk} GB, "
        f"self-destruct {a.self_destruct_s}s, stopAt {body['stopAt']}")
    # Idempotency-Key = pod name (unique per run+attempt): a retried
    # create after a lost response returns the same pod, never a second.
    st, pod = api("POST", "/pods", body, idem=a.name)
    pod_id = pod["id"]
    with open(a.id_file, "w") as f:
        f.write(pod_id)
    cost = float(pod.get("cost") or 0.0)
    log(f"pod {pod_id} created, status {pod.get('status')}, "
        f"cost ${cost:.4f}/hr, dc {pod.get('dataCenterId')}")
    write_github_output(pod_id=pod_id, cost_per_hr=f"{cost:.4f}")
    with open(a.meta_file, "w") as f:
        json.dump({"pod_id": pod_id, "name": a.name, "cost_per_hr": cost,
                   "created_at": now.isoformat(), "request": body,
                   "response": {k: pod.get(k) for k in
                                ("status", "dataCenterId", "cloud", "cpu",
                                 "cost", "stopAt", "restarts")}},
                  f, indent=2)
    if cost > a.max_hourly:
        log(f"cost ${cost}/hr exceeds --max-hourly ${a.max_hourly}: deleting")
        delete_pod(pod_id)
        sys.exit(2)


def cmd_wait(a):
    pod_id = open(a.id_file).read().strip()
    deadline = time.time() + a.timeout_s
    while True:
        st, pod = api("GET", f"/pods/{pod_id}")
        status = pod.get("status")
        if status == "RUNNING":
            break
        if status in ("EXITED", "ERROR", "TERMINATED"):
            sys.exit(f"pod {pod_id} reached {status} before running")
        if time.time() > deadline:
            sys.exit(f"pod {pod_id} not RUNNING after {a.timeout_s}s ({status})")
        log(f"pod {pod_id} status {status}")
        time.sleep(10)
    res = pod_exec(pod_id, ["sh", "-c", "uname -a; nproc; cat /etc/os-release | head -2"],
                   busy_deadline_s=max(0, deadline - time.time()))
    log(f"exec ok (exit {res.get('exitCode')}): {res.get('stdout', '').strip()}")
    if res.get("exitCode") != 0:
        sys.exit("first exec failed")


def cmd_start(a):
    pod_id = open(a.id_file).read().strip()
    # Pod-side bootstrap: fetch this exact commit of the (public) repo,
    # then run the bench detached. Everything the run needs comes from
    # pinned, sha256-checked URLs; the pod never sees a secret.
    for x in a.bench_args:
        if not re.fullmatch(r"[A-Za-z0-9=,._/-]+", x):
            sys.exit(f"refusing bench arg {x!r}: only [A-Za-z0-9=,._/-] allowed")
    # llm.rattle uses SHA-256 object names (64 hex); allow SHA-1 too.
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", a.sha):
        sys.exit(f"--sha must be a full commit sha, got {a.sha!r}")
    if not re.fullmatch(r"[A-Za-z0-9._/-]+\.py", a.script) or ".." in a.script:
        sys.exit(f"refusing script {a.script!r}")
    bench_args = " ".join(a.bench_args)
    boot = (
        "set -eu; mkdir -p {out}; cd /root; "
        # clone (not init) so git picks up the repo's object format
        "rm -rf llm.rattle; git clone -q --depth 1 --no-checkout {repo} llm.rattle; "
        "cd llm.rattle; git fetch -q --depth 1 origin {sha}; git checkout -q {sha}; "
        "echo \"commit $(git rev-parse HEAD)\" > {out}/commit.txt; "
        "python3 -I {script} --out {out} {args}"
    ).format(out=OUT_DIR, repo=a.repo, sha=a.sha, args=bench_args,
             script=a.script)
    script = (f"mkdir -p {OUT_DIR}; "
              f"setsid nohup sh -c '( {boot} ); echo $? > {OUT_DIR}/EXIT' "
              f"> {OUT_DIR}/bench.log 2>&1 < /dev/null & echo started")
    if "'" in boot:
        sys.exit("internal: bootstrap must not contain single quotes")
    res = pod_exec(pod_id, ["sh", "-c", script], timeout=15)
    log(f"start: exit {res.get('exitCode')} {res.get('stdout', '').strip()}")
    if "started" not in (res.get("stdout") or ""):
        sys.exit(f"bench did not start: {res}")


def cmd_poll(a):
    pod_id = open(a.id_file).read().strip()
    deadline = time.time() + a.deadline_s
    offset = 0
    while True:
        res = pod_exec(pod_id, ["sh", "-c",
                                f"tail -c +{offset + 1} {OUT_DIR}/bench.log | head -c 200000; "
                                f"printf '\\n@@EXIT@@'; cat {OUT_DIR}/EXIT 2>/dev/null || true"],
                       timeout=15)
        out = res.get("stdout") or ""
        chunk, _, exit_txt = out.rpartition("\n@@EXIT@@")
        if chunk:
            sys.stdout.write(chunk + ("\n" if not chunk.endswith("\n") else ""))
            sys.stdout.flush()
            offset += len(chunk.encode())
        exit_txt = exit_txt.strip()
        if exit_txt:
            code = int(exit_txt)
            log(f"pod-side bench finished with exit {code}")
            write_github_output(bench_exit=code)
            return code
        if time.time() > deadline:
            log(f"runtime cap reached ({a.deadline_s}s): stopping the bench")
            pod_exec(pod_id, ["sh", "-c", "pkill -f pod_bench.py; pkill -f pod_paris.py; "
                              "pkill llama-bench; pkill llama-server; "
                              "pkill -f engine_v; pkill -f engine_qwen4; true"],
                     timeout=10)
            write_github_output(bench_exit=124)
            return 124
        time.sleep(a.interval_s)


def cmd_fetch(a):
    pod_id = open(a.id_file).read().strip()
    res = pod_exec(pod_id, ["sh", "-c",
                            f"cd /root && tar czf /root/out.tgz out && "
                            f"stat -c %s /root/out.tgz && sha256sum /root/out.tgz"],
                   timeout=25)
    if res.get("exitCode") != 0:
        sys.exit(f"tar on pod failed: {res}")
    size_s, sha_line = (res["stdout"] or "").strip().splitlines()[:2]
    size, want = int(size_s), sha_line.split()[0]
    chunk = 512 * 1024  # base64 of 512 KiB ~ 683 KiB < 1 MiB exec cap
    buf = bytearray()
    for i in range((size + chunk - 1) // chunk):
        r = pod_exec(pod_id, ["sh", "-c",
                              f"dd if=/root/out.tgz bs={chunk} skip={i} count=1 "
                              f"2>/dev/null | base64 -w0"], timeout=25)
        if r.get("truncated") or r.get("exitCode") != 0:
            sys.exit(f"chunk {i} failed: exit {r.get('exitCode')} truncated {r.get('truncated')}")
        buf += base64.b64decode(r["stdout"])
    got = hashlib.sha256(buf).hexdigest()
    if len(buf) != size or got != want:
        sys.exit(f"download mismatch: {len(buf)}/{size} B, sha {got} != {want}")
    with open(a.dest, "wb") as f:
        f.write(buf)
    log(f"fetched {a.dest} ({size} B, sha256 {got})")


def delete_pod(pod_id):
    st, _ = api("DELETE", f"/pods/{pod_id}", allow=(404,))
    log(f"DELETE {pod_id} -> {st}")
    for _ in range(24):
        st, pod = api("GET", f"/pods/{pod_id}", allow=(404,))
        if st == 404:
            log(f"pod {pod_id} confirmed gone (404)")
            return True
        time.sleep(5)
    log(f"::error::pod {pod_id} still visible after delete; check the Runpod console")
    return False


def cmd_delete(a):
    ids = set()
    if a.id_file and os.path.exists(a.id_file):
        pid = open(a.id_file).read().strip()
        if pid:
            ids.add(pid)
    # Also sweep by exact name: catches a pod whose create response was
    # lost (id file never written). Only exact-name matches are touched.
    st, page = api("GET", "/pods?limit=1000")
    for p in (page or {}).get("pods", []):
        if p.get("name") == a.name:
            ids.add(p["id"])
    if not ids:
        log(f"no pod named {a.name} and no id file: nothing to delete")
        return
    ok = all(delete_pod(i) for i in sorted(ids))
    if not ok:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--name", required=True)
    c.add_argument("--cpu", required=True)
    c.add_argument("--vcpu", type=int, required=True)
    c.add_argument("--disk", type=int, default=20)
    c.add_argument("--data-center", default="")
    c.add_argument("--self-destruct-s", type=int, required=True)
    c.add_argument("--max-hourly", type=float, required=True)
    c.add_argument("--id-file", required=True)
    c.add_argument("--meta-file", required=True)
    w = sub.add_parser("wait")
    w.add_argument("--id-file", required=True)
    w.add_argument("--timeout-s", type=int, default=600)
    s = sub.add_parser("start")
    s.add_argument("--id-file", required=True)
    s.add_argument("--repo", required=True)
    s.add_argument("--sha", required=True)
    s.add_argument("--script", default="bench-runpod/pod_bench.py")
    s.add_argument("bench_args", nargs=argparse.REMAINDER)
    p = sub.add_parser("poll")
    p.add_argument("--id-file", required=True)
    p.add_argument("--deadline-s", type=int, required=True)
    p.add_argument("--interval-s", type=int, default=20)
    f = sub.add_parser("fetch")
    f.add_argument("--id-file", required=True)
    f.add_argument("--dest", required=True)
    d = sub.add_parser("delete")
    d.add_argument("--id-file", default="")
    d.add_argument("--name", required=True)
    a = ap.parse_args()
    if a.cmd == "start" and a.bench_args[:1] == ["--"]:
        a.bench_args = a.bench_args[1:]
    rc = {"create": cmd_create, "wait": cmd_wait, "start": cmd_start,
          "poll": cmd_poll, "fetch": cmd_fetch, "delete": cmd_delete}[a.cmd](a)
    if a.cmd == "poll":
        sys.exit(0)  # bench exit is reported via GITHUB_OUTPUT, judged later
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
