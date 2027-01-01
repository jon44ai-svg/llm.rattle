#!/usr/bin/env python3
"""HF API metadata only: repo existence/sha/tags + search. Slim expand
(siblings expand stalls through this VM proxy, observed 2027-01-01)."""
import json, os, subprocess, urllib.parse
from probe import REPOS, SEARCHES
HERE = os.path.dirname(os.path.abspath(__file__))

def get(url):
    for _ in range(3):
        r = subprocess.run(["curl", "-gs", "--max-time", "10", "-w", "\n%{http_code}", url],
                           capture_output=True, text=True)
        body, _, code = r.stdout.rpartition("\n")
        if code in ("200", "404"):
            return int(code), json.loads(body) if body else {}
    return 0, {}

os.makedirs(os.path.join(HERE, "hf"), exist_ok=True)
out = {}
for repo in REPOS:
    code, d = get("https://huggingface.co/api/models/%s"
                  "?expand[]=sha&expand[]=tags&expand[]=lastModified" % repo)
    out[repo] = {"http": code, "sha": d.get("sha"),
                 "lastModified": d.get("lastModified"), "tags": d.get("tags")}
    print(repo, code, (d.get("sha") or "")[:8], flush=True)
json.dump(out, open(os.path.join(HERE, "hf", "repos.json"), "w"), indent=1)
for q in SEARCHES:
    code, d = get("https://huggingface.co/api/models?search=%s&limit=20&expand[]=id"
                  % urllib.parse.quote(q))
    ids = [m["id"] for m in d] if isinstance(d, list) else []
    json.dump(ids, open(os.path.join(HERE, "hf",
                "search__" + q.replace(" ", "_") + ".json"), "w"), indent=1)
    print("search", q, code, ids, flush=True)
print("DONE")
