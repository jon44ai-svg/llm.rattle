"""Safety checks for tools/archive_manifest.py (CLAUDE rule 13)."""
import collections, hashlib, json, os, re

TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
OPEN_STATUSES = ("todo", "doing", "blocked")


def load_config(path):
    with open(path) as f:
        return json.load(f)


def top_dirs(root):
    return sorted(d for d in os.listdir(root)
                  if os.path.isdir(os.path.join(root, d)))


def keep_reason(name, config):
    if name in config["keep_exact"]:
        return config["keep_exact"][name]
    for prefix, reason in sorted(config["keep_prefixes"].items()):
        if name.startswith(prefix):
            return reason
    return None


def scan_text_files(root, config):
    """Yield (relpath, top_dir, text) for scannable files."""
    exts = tuple(config["scan_extensions"])
    excluded = set(config["scan_exclude_files"])
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if d not in config["scan_exclude_dirs"])
        for filename in sorted(filenames):
            if not filename.endswith(exts):
                continue
            rel = os.path.relpath(os.path.join(dirpath, filename), root)
            if rel in excluded:
                continue
            with open(os.path.join(root, rel), errors="ignore") as f:
                yield rel, rel.split(os.sep)[0], f.read()


def mention_hits(root, config, names):
    """Check 1+3: external mentions and sys.path wiring, one pass."""
    mentions = collections.defaultdict(list)
    syspath = collections.defaultdict(list)
    for rel, owner, text in scan_text_files(root, config):
        found = names.intersection(TOKEN.findall(text))
        for name in sorted(found):
            if name == owner:
                continue
            mentions[name].append(rel)
            if rel.endswith(".py") and "sys.path" in text:
                syspath[name].append(rel)
    return mentions, syspath


def kanban_hits(root, names):
    """Check 2: open kanban rows naming the dir (last line per id wins)."""
    rows = {}
    path = os.path.join(root, ".kanban", "items.jsonl")
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    rows[row["id"]] = row
    hits = collections.defaultdict(list)
    for row in rows.values():
        if row["status"] not in OPEN_STATUSES:
            continue
        text = " ".join(str(row.get(k) or "")
                        for k in ("title", "note", "branch"))
        for name in sorted(names.intersection(TOKEN.findall(text))):
            hits[name].append(row["id"])
    return hits


def dir_stats(root, name, config):
    """File/line/byte counts plus content hash over sorted paths+hashes."""
    files = lines = size = 0
    digest = hashlib.sha256()
    base = os.path.join(root, name)
    excluded = set(config.get("stats_exclude_relpaths", []))
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(
            d for d in dirnames
            if os.path.relpath(os.path.join(dirpath, d), root)
            not in excluded)
        for filename in sorted(filenames):
            path = os.path.join(dirpath, filename)
            with open(path, "rb") as f:
                blob = f.read()
            files += 1
            lines += blob.count(b"\n")
            size += len(blob)
            digest.update(os.path.relpath(path, base).encode() + b"\0")
            digest.update(hashlib.sha256(blob).digest())
    return {"files": files, "lines": lines, "bytes": size,
            "content_sha256": digest.hexdigest()}


def verdict(name, config, mentions, syspath, kanban, codegraph):
    reason = keep_reason(name, config)
    if reason:
        return "keep", [reason]
    blocked = []
    if mentions.get(name):
        blocked.append(f"mentioned by {len(mentions[name])} external files")
    if kanban.get(name):
        blocked.append(f"open kanban rows {sorted(kanban[name])}")
    if syspath.get(name):
        blocked.append(f"sys.path wiring in {sorted(syspath[name])}")
    if codegraph.get(name):
        blocked.append(f"codegraph dependents {sorted(codegraph[name])}")
    return ("blocked", blocked) if blocked else ("archive-candidate", [])


