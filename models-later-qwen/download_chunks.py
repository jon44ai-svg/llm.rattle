#!/usr/bin/env python3
"""Resumable parallel-range downloader for large GGUF shards.

VM egress is ~0.6 MB/s per connection and ~4 MB/s aggregate, so a
33 GB shard needs parallel ranges. Chunks (16 MiB) are pwrite()n into
a preallocated .part file; a .chunks bitmap sidecar records finished
chunks so a restart resumes. On completion the caller verifies
sha256 against the HF LFS oid and renames.

Usage: download_chunks.py URL SIZE OUT [WORKERS]
"""
import os, sys, threading, time, urllib.request

CHUNK = 4 * 1024 * 1024  # connections die after ~15 MB; stay well under


def fetch_range(url, start, end):
    """Fetch [start,end], resuming sub-ranges on truncated reads."""
    buf = bytearray()
    while len(buf) < end - start + 1:
        req = urllib.request.Request(url, headers={
            "Range": f"bytes={start + len(buf)}-{end}",
            "User-Agent": "llm-rattle-s442"})
        with urllib.request.urlopen(req, timeout=120) as r:
            if r.status != 206:
                raise RuntimeError(f"expected 206, got {r.status}")
            while True:
                piece = r.read(1 << 20)
                if not piece:
                    break
                buf += piece
    return bytes(buf)


def main():
    url, size, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    part, bitmap_path = out + ".part", out + ".chunks"
    n_chunks = (size + CHUNK - 1) // CHUNK
    done = bytearray(n_chunks)
    if os.path.exists(bitmap_path):
        saved = open(bitmap_path, "rb").read()
        done[:len(saved)] = saved[:n_chunks]
    if not os.path.exists(part) or os.path.getsize(part) != size:
        with open(part, "wb") as f:
            f.truncate(size)
        if not os.path.exists(bitmap_path):
            done = bytearray(n_chunks)
    fd = os.open(part, os.O_WRONLY)
    lock = threading.Lock()
    state = {"next": 0, "finished": sum(done), "bytes": 0, "t0": time.time()}

    def save_bitmap():
        with open(bitmap_path, "wb") as f:
            f.write(bytes(done))

    def worker():
        while True:
            with lock:
                while state["next"] < n_chunks and done[state["next"]]:
                    state["next"] += 1
                i = state["next"]
                if i >= n_chunks:
                    return
                state["next"] += 1
            start, end = i * CHUNK, min(size, (i + 1) * CHUNK) - 1
            for attempt in range(20):
                try:
                    data = fetch_range(url, start, end)
                    if len(data) != end - start + 1:
                        raise RuntimeError(f"short read {len(data)}")
                    break
                except Exception as e:
                    print(f"chunk {i} attempt {attempt}: {e}", flush=True)
                    time.sleep(min(30, 2 * attempt + 1))
            else:
                print(f"chunk {i} FAILED permanently", flush=True)
                os._exit(1)
            os.pwrite(fd, data, start)
            with lock:
                done[i] = 1
                state["finished"] += 1
                state["bytes"] += len(data)
                save_bitmap()
                el = time.time() - state["t0"]
                print(f"{out}: chunks {state['finished']}/{n_chunks} "
                      f"session {state['bytes']/1e6:.0f} MB "
                      f"{state['bytes']/max(el,1)/1e6:.2f} MB/s", flush=True)

    threads = [threading.Thread(target=worker, daemon=True)
               for _ in range(workers)]
    for t in threads: t.start()
    for t in threads: t.join()
    os.close(fd)
    if sum(done) == n_chunks:
        os.rename(part, out)
        os.unlink(bitmap_path)
        print(f"DONE {out} {size} bytes", flush=True)
    else:
        print(f"INCOMPLETE {sum(done)}/{n_chunks}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
