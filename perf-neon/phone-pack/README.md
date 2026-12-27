# perf-neon/phone-pack — s280 phone pack prep (no phone yet)

Everything needed for the first on-device NEON check, prepared and
validated on x86 **[VM]**; **no phone numbers exist or are claimed**.
Target: Jo's realme (Dimensity 7050, Mali-G68) when available.

## Pack + verify (here)

`sh pack.sh [out.tar.gz]` — runs both x86 oracle suites in temp
copies (`perf-neon/run.sh`: emulation oracle + clang aarch64
dotprod syntax-check; `perf-neon-repack/run.sh`: 2040-case
round-trip + kernel feed), then tarballs sources + `MANIFEST.sha256`.

## Run (phone)

1. Copy tarball to phone, unpack, `sh run-on-phone.sh`
   (Termux: `pkg install clang` first; or adb + NDK clang via `CC=`).
2. Script verifies manifest, checks `asimddp` in `/proc/cpuinfo`,
   builds `test_neon.c` with `-march=armv8.2-a+dotprod`, runs the
   scalar-oracle exactness check, tees `results-phone.txt`.
3. Send back `results-phone.txt` + the Features line.

## Gates after correctness

- Exact S/M/T on device = pass; any mismatch stops the lane.
- Only then timing: quiet device, plugged in, cooled, airplane
  mode; label every number `[realme t1]`, never compare to [VM].
- Repack feed on device (`test_kernel_feed.c` + fixture from
  `test_repack.py`) before any engine-shaped prototype.
- Rattle aarch64 codegen is still upstream-blocked (DESIGN.md);
  this pack de-risks the kernel/repack contract only.
