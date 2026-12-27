#!/usr/bin/env python3
"""s294: every relative markdown link in the repo resolves."""
import os, re, sys, urllib.parse
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
broken, total, files = [], 0, 0
for dp, dn, fn in os.walk(root):
    dn[:] = [d for d in dn if d != ".git"]
    for f in fn:
        if not f.endswith(".md"):
            continue
        p = os.path.join(dp, f); files += 1
        for m in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", open(p, errors="ignore").read()):
            u = m.group(1).strip().strip("<>").split()[0]
            if re.match(r"^(https?:|mailto:|#|sandbox:)", u):
                continue
            total += 1
            path = urllib.parse.unquote(u.split("#")[0])
            if path and not os.path.exists(os.path.normpath(os.path.join(os.path.dirname(p), path))):
                broken.append((os.path.relpath(p, root), u))
print(f"check_links: {files} md files, {total} relative links, {len(broken)} broken")
for b in broken:
    print("BROKEN", *b)
sys.exit(1 if broken else 0)
