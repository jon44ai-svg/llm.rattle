#!/usr/bin/env python3
"""OpenAI-compatible shim for llm.rattle engines (s693).

Stdlib only. Serves GET /v1/models and POST /v1/chat/completions
so OpenWebUI (installed at runtime in Colab, never vendored here)
can chat with the shipped engine and the rollback side by side.

Honest limits, by design:
- The engine binary is ONE-SHOT: `--prompt/--system/--gen/--temp`
  in, `text_begin ... text_end` out at the end. There is no
  resident session and no token stream to forward, so every
  request spawns the engine and pays model load + prefill again.
  Multi-turn history is flattened into the prompt text.
- `stream: true` returns SSE chunks of the COMPLETED text
  (post-hoc chunking, header `X-LlmRattle-Streaming: post-hoc`),
  not live tokens. It exists so OpenWebUI's streaming UI works.
- Requests are serialized behind one lock: on a 2-vCPU Colab
  runtime, side-by-side models answer one after the other
  instead of thrashing the same cores.
- Greedy temp=0 goes through the exact engine CLI path the
  gen_sha gates use; the shim adds no sampling of its own.

Usage:
  python3 tools/openwebui_shim.py --gguf model.gguf \
      --model llm.rattle-residue=/path/engine_residue \
      --model llm.rattle-vnni-rollback=/path/engine_v20vnni \
      --port 8080
"""
import argparse
import json
import os
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
MODELS: dict = {}
GGUF = ""
TIMEOUT = 900
GEN_DEFAULT = 256
GEN_MAX = 1024


def flatten(messages):
    """(system, prompt) from OpenAI chat messages.

    Engine takes one --system and one --prompt; earlier turns are
    flattened into the prompt as a plain transcript."""
    system = []
    turns = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):  # OpenAI content parts
            content = "".join(
                p.get("text", "") for p in content
                if isinstance(p, dict) and p.get("type") == "text")
        content = str(content).strip()
        if not content:
            continue
        if role == "system":
            system.append(content)
        elif role == "assistant":
            turns.append(("Assistant", content))
        else:
            turns.append(("User", content))
    if not turns:
        raise ValueError("no user message")
    if len(turns) == 1 and turns[0][0] == "User":
        prompt = turns[0][1]
    else:
        prompt = "\n\n".join(f"{r}: {c}" for r, c in turns)
        if turns[-1][0] == "User":
            prompt += "\n\nAssistant:"
    return "\n\n".join(system), prompt


def run_engine(binary, system, prompt, gen, temp, top_k, seed):
    cmd = [binary, GGUF, "--prompt", prompt, "--gen", str(gen),
           "--temp", str(temp)]
    cmd += ["--system", system] if system else ["--no-system"]
    if top_k:
        cmd += ["--top-k", str(top_k)]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True,
                       timeout=TIMEOUT)
    wall = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(
            f"engine rc={r.returncode}: {(r.stderr or r.stdout)[-500:]}")
    if "text_begin\n" not in r.stdout or "\ntext_end" not in r.stdout:
        raise RuntimeError(f"engine output missing text markers: "
                           f"{r.stdout[-500:]}")
    text = r.stdout.split("text_begin\n", 1)[1].split("\ntext_end", 1)[0]
    gen_ids = [ln for ln in r.stdout.splitlines()
               if ln.startswith("gen ")]
    timing = {}
    for ln in r.stdout.splitlines():
        if ln.startswith("timing "):
            timing = dict(p.split("=", 1) for p in ln.split()[1:]
                          if "=" in p)
    return text.strip(), len(gen_ids), timing, wall


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep Colab cell readable
        print(f"[shim] {self.command} {self.path}", flush=True)

    def _json(self, code, obj, extra=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code, msg):
        self._json(code, {"error": {"message": msg,
                                     "type": "llm_rattle_shim",
                                     "code": code}})

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._json(200, {"object": "list", "data": [
                {"id": mid, "object": "model", "owned_by": "llm.rattle"}
                for mid in MODELS]})
        elif self.path.rstrip("/") in ("/health", "/v1/health", ""):
            self._json(200, {"status": "ok", "models": list(MODELS),
                             "streaming": "post-hoc",
                             "session": "one-shot subprocess per request"})
        else:
            self._error(404, f"unknown path {self.path}")

    def do_POST(self):
        if self.path.rstrip("/") not in ("/v1/chat/completions",
                                          "/chat/completions"):
            return self._error(404, f"unknown path {self.path}")
        try:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:  # noqa: BLE001 - report as 400
            return self._error(400, f"bad JSON: {e}")
        model = req.get("model", "")
        if model not in MODELS:
            return self._error(404, f"unknown model {model!r}; "
                                    f"have {sorted(MODELS)}")
        try:
            system, prompt = flatten(req.get("messages") or [])
            gen = int(req.get("max_tokens")
                      or req.get("max_completion_tokens")
                      or GEN_DEFAULT)
            gen = max(1, min(gen, GEN_MAX))
            temp = float(req.get("temperature", 0.0))
            temp = max(0.0, min(temp, 2.0))
            top_k = int(req.get("top_k") or 0)
            seed = req.get("seed")
            seed = int(seed) if seed is not None else None
        except Exception as e:  # noqa: BLE001
            return self._error(400, str(e))
        try:
            with LOCK:  # serialize: 2-vCPU side-by-side, no thrash
                text, n_gen, timing, wall = run_engine(
                    MODELS[model], system, prompt, gen, temp,
                    top_k, seed)
        except subprocess.TimeoutExpired:
            return self._error(504, f"engine timeout after {TIMEOUT}s")
        except Exception as e:  # noqa: BLE001
            return self._error(502, str(e))
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        print(f"[shim] {model} gen={n_gen} wall={wall:.1f}s "
              f"timing={timing}", flush=True)
        if req.get("stream"):
            return self._stream(cid, created, model, text)
        self._json(200, {
            "id": cid, "object": "chat.completion",
            "created": created, "model": model,
            "choices": [{"index": 0,
                         "message": {"role": "assistant",
                                     "content": text},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0,
                      "completion_tokens": n_gen,
                      "total_tokens": n_gen},
            "llm_rattle": {"wall_s": round(wall, 2),
                           "timing": timing,
                           "streaming": "post-hoc",
                           "session": "one-shot subprocess"}})

    def _stream(self, cid, created, model, text):
        # Post-hoc SSE: engine prints text only at the end.
        chunks = []
        words = text.split(" ")
        for i in range(0, len(words), 4):
            piece = " ".join(words[i:i + 4])
            if i + 4 < len(words):
                piece += " "
            chunks.append(piece)
        body = b""
        for piece in chunks or [""]:
            ev = {"id": cid, "object": "chat.completion.chunk",
                  "created": created, "model": model,
                  "choices": [{"index": 0,
                               "delta": {"content": piece},
                               "finish_reason": None}]}
            body += f"data: {json.dumps(ev)}\n\n".encode()
        ev = {"id": cid, "object": "chat.completion.chunk",
              "created": created, "model": model,
              "choices": [{"index": 0, "delta": {},
                           "finish_reason": "stop"}]}
        body += f"data: {json.dumps(ev)}\n\n".encode()
        body += b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-LlmRattle-Streaming", "post-hoc")
        self.end_headers()
        self.wfile.write(body)


def main():
    global GGUF, TIMEOUT, GEN_DEFAULT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--model", action="append", required=True,
                    metavar="ID=BINARY")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--gen-default", type=int, default=256)
    a = ap.parse_args()
    if not os.path.isfile(a.gguf):
        ap.error(f"--gguf not a file: {a.gguf}")
    GGUF, TIMEOUT, GEN_DEFAULT = a.gguf, a.timeout, a.gen_default
    for spec in a.model:
        mid, _, binary = spec.partition("=")
        if not mid or not binary:
            ap.error(f"--model wants ID=BINARY, got {spec!r}")
        if not os.path.isfile(binary):
            ap.error(f"--model {mid}: binary not a file: {binary}")
        MODELS[mid] = binary
    srv = Server((a.host, a.port), Handler)
    print(f"[shim] http://{a.host}:{a.port}/v1 models={list(MODELS)} "
          f"gguf={GGUF} (one-shot subprocess per request, "
          f"post-hoc streaming)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
