#!/usr/bin/env python3
"""s771: GGUF header-only parse + HF API metadata only. No downloads."""
import json, os, struct, urllib.request, urllib.parse

GGUF = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
HERE = os.path.dirname(os.path.abspath(__file__))

def gguf_header(path):
    f = open(path, "rb")
    magic, ver, nt, nkv = struct.unpack("<IIQQ", f.read(24))
    assert magic == 0x46554747, hex(magic)
    def s():
        (n,) = struct.unpack("<Q", f.read(8)); return f.read(n).decode()
    def val(t):
        fmt = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"B",10:"Q",11:"q",12:"d"}
        if t == 8: return s()
        if t == 9:
            (et,) = struct.unpack("<I", f.read(4)); (n,) = struct.unpack("<Q", f.read(8))
            return [val(et) for _ in range(n)]
        sz = struct.calcsize("<"+fmt[t]); return struct.unpack("<"+fmt[t], f.read(sz))[0]
    kv = {}
    for _ in range(nkv):
        k = s(); (t,) = struct.unpack("<I", f.read(4)); v = val(t)
        kv[k] = f"<{len(v)} items>" if isinstance(v, list) else v
    tensors = []
    for _ in range(nt):
        name = s(); (nd,) = struct.unpack("<I", f.read(4))
        dims = struct.unpack("<%dQ" % nd, f.read(8*nd))
        typ, off = struct.unpack("<IQ", f.read(12))
        tensors.append({"name": name, "dims": list(dims), "type": typ})
    return {"file": os.path.basename(path), "size": os.path.getsize(path),
            "version": ver, "n_tensors": nt, "n_kv": nkv, "kv": kv,
            "tensor_names": [t["name"] for t in tensors]}

REPOS = ["unsloth/Qwen3-0.6B-GGUF", "unsloth/Qwen3-1.7B-GGUF",
         "unsloth/Qwen3-4B-GGUF", "unsloth/Qwen3.5-0.8B-GGUF",
         "unsloth/Qwen3.5-2B-GGUF", "unsloth/Qwen3.5-4B-GGUF",
         "unsloth/Qwen3.5-35B-A3B-GGUF", "unsloth/Qwen3.8-27B-GGUF",
         "unsloth/Qwen3.8-Flash-Next-GGUF", "unsloth/Qwen4-35B-A3B-GGUF",
         "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.8-27B",
         "Qwen/Qwen3.8-Flash-Next", "Qwen/Qwen4-35B-A3B",
         "Qwen/Qwen3-0.6B",
         "unsloth/Qwen3.5-0.8B-MTP-GGUF", "unsloth/Qwen3.5-2B-MTP-GGUF",
         "unsloth/Qwen3.5-4B-MTP-GGUF", "unsloth/Qwen3.5-35B-A3B-MTP-GGUF",
         "unsloth/Qwen3.8-27B-MTP-GGUF", "unsloth/Qwen4-35B-A3B-MTP-GGUF",
         "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-35B-A3B"]
SEARCHES = ["Qwen3 MTP", "Qwen MTP GGUF", "Qwen3 EAGLE", "Qwen3.5 MTP"]

def hf(url):
    # curl, not urllib: urllib read-times-out through this VM's proxy
    # while curl succeeds (observed 2027-01-01, same URL).
    import subprocess
    out = subprocess.run(["curl", "-gsf", "--max-time", "10", "--retry", "2", "--retry-delay", "1", url],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)

if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "hf"), exist_ok=True)
    g = gguf_header(GGUF)
    json.dump(g, open(os.path.join(HERE, "gguf-0p6b-header.json"), "w"), indent=1)
    print("GGUF", g["n_tensors"], "tensors", g["n_kv"], "kv")
    print("mtp/nextn kv:", {k: v for k, v in g["kv"].items()
          if any(x in k.lower() for x in ("mtp", "nextn"))})
    print("mtp/nextn tensors:", [n for n in g["tensor_names"]
          if any(x in n.lower() for x in ("mtp", "nextn"))])
    print("arch/block:", g["kv"].get("general.architecture"),
          g["kv"].get("qwen3.block_count"))
    for repo in REPOS:
        try:
            d = hf("https://huggingface.co/api/models/%s?expand[]=siblings&expand[]=sha&expand[]=lastModified&expand[]=tags" % repo)
        except Exception as e:
            print(repo, "ABSENT/ERROR", type(e).__name__); continue
        slim = {k: d.get(k) for k in
                ("id", "sha", "lastModified", "tags", "pipeline_tag", "config", "cardData")}
        slim["siblings"] = [{"rfilename": s["rfilename"], "size": s.get("size")}
                            for s in d.get("siblings", [])]
        fn = os.path.join(HERE, "hf", repo.replace("/", "__") + ".json")
        json.dump(slim, open(fn, "w"), indent=1)
        hits = [s["rfilename"] for s in slim["siblings"]
                if any(x in s["rfilename"].lower() for x in ("mtp", "nextn", "eagle", "draft"))]
        blob = json.dumps({k: slim[k] for k in ("tags", "config", "cardData")}).lower()
        kw = [w for w in ("mtp", "nextn", "multi-token", "multi_token") if w in blob]
        print(repo, "files=%d" % len(slim["siblings"]), "mtp-files=", hits, "meta-kw=", kw)
    for q in SEARCHES:
        d = hf("https://huggingface.co/api/models?search=%s&limit=20"
               % urllib.parse.quote(q))
        ids = [m["id"] for m in d]
        json.dump(ids, open(os.path.join(HERE, "hf",
                    "search__" + q.replace(" ", "_") + ".json"), "w"), indent=1)
        print("search", repr(q), ids[:20])
