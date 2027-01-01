#!/usr/bin/env python3
"""Colab notebook prep gate (s334): validate, never execute in Colab.

Stdlib only, no model/compiler/network. Checks the notebook is
run-ready as committed: valid JSON, outputs cleared, every code
cell compiles, the parameters cell execs and its candidate specs
all point at real engine dirs with pinned gen_sha/simplify gates,
pins are well-formed hashes, candidates off by default, and the
README refresh line agrees on the spec count. A green run here
does NOT mean the notebook was run in Colab (rule 9/11); that
remains a manual Colab session, labelled [Colab tN].
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
NB = ROOT / "notebooks" / "llm-rattle-bench-colab.ipynb"
README = ROOT / "notebooks" / "README.md"
F32_SHA = "6f9867799d6f"
F16_SHA = "4a9dee8c4031"


def main() -> int:
    nb = json.loads(NB.read_text())
    cells = nb["cells"]
    assert nb.get("nbformat") == 4, "nbformat != 4"
    for i, cell in enumerate(cells):
        assert not cell.get("outputs"), f"cell {i} has baked outputs"
        assert cell.get("execution_count") is None, f"cell {i} executed"
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"<cell {i}>", "exec")
    params = next("".join(c["source"]) for c in cells
                  if c["cell_type"] == "code"
                  and "CANDIDATE_SPECS" in "".join(c["source"]))
    ns: dict = {}
    exec(params, ns)  # parameters cell only: assignments + print
    specs = ns["CANDIDATE_SPECS"]
    assert ns["CANDIDATE_DIRS"] == [], "candidates must be off by default"
    assert ns["EXPECTED_GEN_SHA"] == F32_SHA
    for key in ("COMPILER_ZIP_SHA256", "COMPILER_BIN_SHA256",
                "MODEL_SHA256", "LIBRARY_TAR_SHA256"):
        assert re.fullmatch(r"[0-9a-f]{64}", ns[key]), key
    # s743: vendored library tarball, no upstream clone.
    assert ns["LIBRARY_TAR"] == "openrattle-01736db1-library.tar.gz"
    assert "openrattle-vendor-2027-01-01" in ns["VENDOR_RELEASE_BASE"]
    # Phase 5 (s737): moved archive/ dirs live in llm.rattle-results at
    # identical paths (notebook clones it lazily via archive_path);
    # a spec dir absent here must be a `move` row in archive/INDEX.md.
    index = (ROOT / "archive" / "INDEX.md").read_text()
    moved = {line.split("|")[1].strip() for line in index.splitlines()
             if line.startswith("| archive/") and "| move |" in line}
    assert ns["RESULTS_REPO"].endswith("llm.rattle-results.git")
    for name, spec in specs.items():
        rel = spec.get("dir", name)
        d = ROOT / rel
        if not (d / "engine.rt").is_file():
            assert rel in moved, f"{name}: no {d}/engine.rt and not a moved dir"
        assert spec["sha"] in (F32_SHA, F16_SHA), f"{name}: sha pin"
        assert spec["simplify_max"] in (0, 1), f"{name}: simplify_max"
        assert spec["cpus"] >= 1, f"{name}: cpus"
    kv = specs["engine-v19-kvauto-auto"]
    assert kv["sha"] == F32_SHA and "--kv" in kv["args"], "kvauto-auto pin"
    assert specs["engine-v19-kvauto-f16"]["sha"] == F16_SHA
    # s693/s694: OpenWebUI side-by-side + bench summary gates.
    whole = "\n".join("".join(c["source"]) for c in cells)
    for needle in ("open-webui", "openwebui_shim.py",
                   "llm.rattle-residue", "llm.rattle-vnni-rollback",
                   "proxyPort({webui_port})", "RUN_OPENWEBUI",
                   "http.client", "NO_PROXY", "free_port",
                   "openwebui-shim.log", "wait_healthy",
                   "uv", "3.12", "openwebui-venv",
                   "llm.rattle-results", "archive_path"):
        assert needle in whole, f"notebook missing {needle}"
    assert ns["ROLLBACK_DIR"] == "engine-v20-vnni"
    assert (ROOT / ns["ROLLBACK_DIR"] / "build.sh").is_file()
    assert ns["BENCH_LEGACY_MODES"] is False
    assert '"residue"' in whole and '"vnni-rollback"' in whole
    assert "gen_sha={sorted(shas)}" not in whole, "list-repr gen_sha"
    assert "bench-fair6 history" not in whole, "stale reference"
    assert "2.2151x" in whole and "KL 0.0" in whole
    shim = ROOT / "tools" / "openwebui_shim.py"
    compile(shim.read_text(), str(shim), "exec")
    assert (ROOT / "tools" / "check_openwebui_shim.py").is_file()
    readme = README.read_text()
    assert f"{len(specs)} specs" in readme, "README spec count stale"
    assert "engine-v19-kvauto" in readme
    print(f"check_notebook: {len(cells)} cells, 0 outputs, "
          f"{len(specs)} candidate specs, openwebui+summary OK; "
          f"not run in Colab")
    return 0


if __name__ == "__main__":
    sys.exit(main())
