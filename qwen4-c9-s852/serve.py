"""Minimal C9 serving CLI (synthetic trunk).

  python3 serve.py --check
  python3 serve.py --request '{"model":"qwen4-synth-c9",
      "prompt_ids":[10,20,30],"max_tokens":8}'
  echo '<json request>' | python3 serve.py   # JSON lines in/out

Named rejects print {"error": "<name>"} and exit 2 (single request)
or as a line (JSON-lines mode). Greedy only; see serving.Server.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serving as sv


def handle(server, req):
    try:
        if isinstance(req, list):
            return server.submit_batch(req)
        return server.submit(req)
    except sv.Reject as e:
        return {"error": str(e)}


def main(argv):
    server = sv.Server()
    if "--check" in argv:
        resp = handle(server, {"model": sv.MODEL_ID,
                               "prompt_ids": [10, 20, 30, 40],
                               "max_tokens": 8})
        assert resp["ids"] == sv.greedy([10, 20, 30, 40], 8), resp
        print("serve --check OK", json.dumps(resp))
        return 0
    if "--request" in argv:
        req = json.loads(argv[argv.index("--request") + 1])
        resp = handle(server, req)
        print(json.dumps(resp))
        return 2 if isinstance(resp, dict) and "error" in resp else 0
    for line in sys.stdin:
        if line.strip():
            print(json.dumps(handle(server, json.loads(line))),
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
