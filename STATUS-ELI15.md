# llm.rattle — plain-English status (ELI15)

Updated 2026-12-30. This page tells you where the project stands
without the shorthand the other docs use. Start here if you are new.

## What is this?

llm.rattle is a program that runs a language model — an LLM, the
kind of AI behind chatbots — on an ordinary CPU, the chip in a
laptop or phone (no GPU needed). We compare it with llama.cpp
(its engine is called ggml), the usual way people run LLMs on CPUs.

It is written in Rattle, a new programming language from Anthropic
whose compiler can check some of the claims the code makes. The
project's question: can a language like that run a real LLM, fast?

## Does it work?

Yes. It reads a prompt, writes an answer, and answers simple
questions such as the capital of France ("Paris"). It runs
Qwen3-0.6B — a small model, 0.6 billion learned settings, small as
LLMs go — and every step of the pipeline is ours. The shipped
version is engine-v20-residue (since 28 December 2026).

## How fast is it?

Two speeds matter:
- prefill — reading the prompt;
- decode — writing the answer, one token at a time.

Both are measured in tokens/sec (tok/s). Only same-machine,
same-thread-count comparisons count.

On a GitHub Actions test machine (Xeon CPU, 1 thread), Qwen3-0.6B,
7 interleaved rounds, 28 December 2026 (`bench-s648/`):

| what | llm.rattle | llama.cpp | speed vs llama.cpp |
|---|---:|---:|---:|
| reading a 128-token prompt (prefill) | 175.7 | 246.6 | 0.71x |
| writing 128 tokens after it (decode) | 22.2 | 20.4 | 1.08x |
| reading a 256-token prompt | 166.7 | 246.6 | 0.68x |
| reading a 512-token prompt | 137.3 | 217.8 | 0.63x |
| reading a 1024-token prompt | 97.2 | 171.8 | 0.57x |
| writing after a 512-token prompt | 20.6 | 20.6 | 0.98x |
| writing after a 1024-token prompt | 16.6 | 19.2 | 0.86x |
| writing with 512 tokens of context | 19.5 | 14.3 | 1.37x |
| writing a long 512-token answer | 21.9 | 18.1 | 1.21x |

Read it like this: we already write answers faster than llama.cpp
at short prompts, and much faster when the conversation is long.
Reading prompts is where we lose — about 71% of llama.cpp's speed
at 128 tokens, 57% at 1024. When the prompt is very long (1024
tokens), writing also slips behind (0.86x). The goal is to beat
llama.cpp (1.05x or more) on reading and writing at once. Not
there yet: reading is the gap.

The next model up, 1.7B, is behind on both (0.87x reading, 0.77x
writing) on the older test machine. The 4B model did not fit in
that machine's memory.

## What happened lately (28–30 December 2026)

- 28 Dec: shipped engine-v20-residue — 4.5% faster at reading and
  1.8% faster at writing than the version before it, with output
  checked bit for bit against the old one.
- 28–29 Dec, overnight: built a candidate called the stack, from
  two more changes to reading prompts, both keeping output
  identical. On an AMD test machine (EPYC 9V74) it read prompts
  1.20x faster than what we ship now. Not shipped: on Intel it
  was slower until we made it switch on only for AMD chips, and
  the rented test machine gave noisy results three times in a row
  (about $0.19 spent).
- 30 Dec: the clean AMD test you approved ran.
  - First on an AMD EPYC 9V45 (9 rounds): prompt reading looked
    1.19x faster, but the noise check missed its bound, so the
    number could not be counted; answer writing came in 1.7%
    slower on a clean measurement, so the "no slower than 1%"
    rule failed. Gate NOT PASS.
  - Then a 15-round replication on a different AMD chip,
    EPYC 7763: prompt reading was only 1.6-1.9% faster (5% was
    needed) with a clean noise check; writing was fine. Combined
    rule NOT PASS.
  - So the stack stays unshipped. The prompt-reading win is real
    on 9V45/9V74-class AMD chips and nearly gone on 7763. Your
    call: park it, or make it switch on only for chips where it
    wins.
- 29-30 Dec, other work: the 29 Dec re-run showed test machines
  can change under one label, so from 30 Dec every result is
  labelled with the exact CPU model and runs from different
  machines are not compared (s717). A newer compiler version was
  approved and pinned, with output still identical (s718). A
  follow-up investigation (s721) showed an older "reading gap"
  between two test setups was a real code difference, not a build
  accident, and that an old benchmark baseline was misleading.
  Earlier that night: a speed-up was left out of the stack because
  it changed answers slightly even though the answers looked a bit
  better (the rule is identical output); later Qwen models (3.5 /
  3.8 / 4) got header-only checks, downloads still paused; a phone
  benchmark pack was prepared; one micro-benchmark was dropped
  because it could not matter; more correctness checks were
  written down.

## What is next

1. Your call on the stack: park, or enable only on winning chips.
2. Reading prompts faster — the main gap, especially on long prompts.
3. Long answers and multi-thread runs.
4. Carry the wins to the 1.7B and 4B models; fix the 4B memory use.
5. Qwen 3.5 / 3.8 / 4 support, when downloads are unpaused.

## Where to look

- `STATUS.md` — the full running log with numbers and evidence.
- `README.md` — what ships now and how to run it.
- `bench-s648/` — the fair speed comparison above.
- `bench-stack-amd/` — the 30 Dec stack runs.
- `.kanban/` — the task board (692 done, 21 todo, 1 in progress,
  6 blocked at this snapshot).
