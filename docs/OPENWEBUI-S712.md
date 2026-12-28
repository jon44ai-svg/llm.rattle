# OpenWebUI on Colab Python 3.13 (s712)

Jo 2026-12-29 01:17 IST, section 13 after the s694 shim fix
(shim came up; this is the next cell): `pip install open-webui`
fails - every open-webui release declares
`Requires-Python >=3.11,<3.13.0a1` and the Colab kernel is
Python 3.13, so pip finds no matching distribution. This is
not fixable by pinning an older open-webui; the cap is on
all versions Jo's pip listed (0.6.x through 0.9.6).

## Hypotheses

Written before the fix runs.

- H1: OpenWebUI runs fine from a separate Python 3.12 venv
  while the kernel stays 3.13 - it only talks HTTP to the
  shim. `uv venv --python 3.12 --managed-python` (uv itself
  pip-installed into the kernel, which supports 3.13)
  downloads CPython 3.12 (~30MB) and `uv pip install
  open-webui` resolves/installs into that venv. Pass line:
  resolver dry-run on a managed-3.12 venv succeeds [VM];
  notebook cell picks the venv path iff kernel Python is
  outside [3.11, 3.13), direct pip otherwise.
- H2: re-running the cell reuses the venv (binary exists ->
  skip install), so the multi-minute install is paid once
  per Colab runtime.
- H3: no regression - check_notebook/shim/links green, shim
  and bench untouched. Real Colab e2e remains Jo's test.

## What landed

- Notebook OpenWebUI cell: kernel Python in [3.11, 3.13)
  keeps direct `pip install open-webui`; outside that range
  (Colab 3.13) it pip-installs `uv` into the kernel, creates
  `openwebui-venv` with `uv venv --python 3.12
  --managed-python`, `uv pip install open-webui` into it,
  and launches `openwebui-venv/bin/open-webui`. Existing venv
  binary is reused. UV cache/python dirs under the work dir.
  Markdown + README note the cap and first-run cost;
  check_notebook needles pin uv/3.12/venv markers.

## Hypotheses checked

- H1 held [VM]: `uv venv --python 3.12 --managed-python`
  downloaded CPython 3.12.16 (29.6MiB) and
  `uv pip install --dry-run open-webui` resolved fully
  against it. Cell simulation with kernel version faked to
  3.13.1 took the venv branch and served; faked 3.12.4 took
  direct pip (stubbed). Full open-webui install + serve on
  Colab not run by Jewel - Jo retests.
- H2 held [VM sim]: pre-existing venv binary -> no install
  commands run, server up.
- H3 held: check_notebook 29/35, check_openwebui_shim,
  check_links 487 md/0 broken; CI gate in PR.
