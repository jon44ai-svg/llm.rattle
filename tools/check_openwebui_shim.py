#!/usr/bin/env python3
"""s693 shim gate: fake one-shot engine, no model/network beyond
localhost. /v1/models, chat (greedy + multi-turn flatten), SSE
post-hoc stream, unknown model, bad JSON. The real-engine Paris
smoke is a local/Colab run, not CI (no GGUF in CI)."""
import json
import pathlib
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
FAKE = """#!/usr/bin/env python3
import sys
args = sys.argv[1:]
prompt = args[args.index("--prompt") + 1] if "--prompt" in args else ""
print("config fake")
print("gen 0 123")
print("text_begin")
print("Paris" if "capital of France" in prompt else f"echo:{prompt}")
print("text_end")
print("timing prefill_tokens=1 prefill_s=0.1 prefill_tok_s=10.0 "
      "decode_tokens=1 decode_s=0.1 decode_tok_s=10.0 load_s=0.01")
"""


def call(port, method, path, body=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.headers, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read().decode()


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        fake = pathlib.Path(td) / "fake_engine"
        fake.write_text(FAKE)
        fake.chmod(0o755)
        gguf = pathlib.Path(td) / "fake.gguf"
        gguf.write_bytes(b"GGUF-fake")
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "tools/openwebui_shim.py"),
             "--gguf", str(gguf), "--port", "18099",
             "--model", f"llm.rattle-residue={fake}",
             "--model", f"llm.rattle-vnni-rollback={fake}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for _ in range(50):
                try:
                    code, _, body = call(18099, "GET", "/health")
                    break
                except Exception:  # noqa: BLE001 - startup wait
                    time.sleep(0.1)
            assert code == 200, body
            code, _, body = call(18099, "GET", "/v1/models")
            ids = [m["id"] for m in json.loads(body)["data"]]
            assert ids == ["llm.rattle-residue",
                           "llm.rattle-vnni-rollback"], ids
            code, _, body = call(18099, "POST", "/v1/chat/completions", {
                "model": "llm.rattle-residue", "temperature": 0,
                "messages": [{"role": "user", "content":
                              "What is the capital of France?"}]})
            assert code == 200, body
            msg = json.loads(body)["choices"][0]["message"]["content"]
            assert msg == "Paris", msg
            # multi-turn flatten reaches the engine prompt
            code, _, body = call(18099, "POST", "/v1/chat/completions", {
                "model": "llm.rattle-vnni-rollback",
                "messages": [
                    {"role": "system", "content": "Be terse."},
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "again"}]})
            assert code == 200 and "User: again" in body, body
            # post-hoc SSE stream
            code, headers, body = call(
                18099, "POST", "/v1/chat/completions", {
                    "model": "llm.rattle-residue", "stream": True,
                    "messages": [{"role": "user", "content":
                                  "What is the capital of France?"}]})
            assert code == 200 and "Paris" in body \
                and body.rstrip().endswith("[DONE]"), body
            assert headers.get("X-LlmRattle-Streaming") == "post-hoc"
            code, _, _ = call(18099, "POST", "/v1/chat/completions", {
                "model": "nope",
                "messages": [{"role": "user", "content": "x"}]})
            assert code == 404, code
            req = urllib.request.Request(
                "http://127.0.0.1:18099/v1/chat/completions",
                data=b"{bad", method="POST",
                headers={"Content-Type": "application/json"})
            try:
                urllib.request.urlopen(req, timeout=10)
                raise AssertionError("bad JSON accepted")
            except urllib.error.HTTPError as e:
                assert e.code == 400, e.code
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    print("check_openwebui_shim: models/chat/stream/errors OK "
          "(fake engine; real Paris smoke is local/Colab)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
