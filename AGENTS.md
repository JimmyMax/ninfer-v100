# AGENTS.md

These rules apply to the whole repository.

## What this repository is

This is the local NInfer line for a **single Tesla V100-PCIE-32GB** (`sm_70`, host GPU 1) with an
**RTX 4080 SUPER** (`sm_89`, host GPU 0) as the second card it is verified on. The fork carries the
upstream perf port (`a738ddd6c`) plus the Volta-specific fixes this card needed; the product is
local serving and benchmarking of the artifacts that exist on this host, not a general-purpose
engine for every deployment. Upstream (`Neroued/ninfer`) targets `sm_120a`; its route tables and
published measurements are not authoritative here, and every inherited tuning constant is a
hypothesis until measured on the card in question.

## Model families and artifacts

The engine loads four explicit families, each with its own executor and Engine core:

| Family | Source | Notes |
|---|---|---|
| Qwen3.5 dense and MoE | `src/models/qwen3_5`, `src/runtime/engine/` | the 27B line, GDN linear attention, MTP and DFlash2 drafters |
| Qwen3.8-Flash-Next | `src/models/qwen4_exp` | up to eight requests, routed experts in host memory or on disk, n-gram table |
| Gemma 4 26B-A4B / 31B | `src/models/gemma4` | GGUF blocks kept as stored, MTP assistant, vision tower |
| Inkling 2 Mini | `src/models/inkling2` | looped-transformer MoE, DSpark drafter, vision |

There is no generic model graph, family base class or runtime weight repacking. Adding a family or
an architecture is an explicit product change; convert a new checkpoint with an existing family's
recipe instead.

`src/models/flint` and `docs/flint.md` describe Recursive's Flint (a 39.8B MoE coding model in a
llama.cpp GGUF), but only pieces of that family arrived with the Inkling 2 merge: the executor and
kernel sources, the GGUF documentation and the Qwen3.5 frontend's Flint tool-call parser. The
headers, the per-directory source list and the Engine core are absent, nothing in the build refers
to the directory, and there is no Flint artifact on this host, so it does not build or run here. Do
not count it as a supported family or spend work on it unless the task is to finish that port.

Two artifact shapes load in place: native v3 profiles (`nvfp4`, `fp8_e4m3fn_row_bf16`,
`q4_g64_fp16`/`q5_g64_fp16`/`q6_g64_fp16`/`q8_g32_fp16`, `bf16`, `fp32`, `int32`) and GGUF-derived
profiles (nineteen `gguf_*` block formats in `gguf_blocks_v1`). `tools/artifact/inspect.py` prints
configurations, objects and bindings without loading weights. The v3 `.ninfer` file is the only
product artifact; the CLI, the server and the benchmarks all go through the public Engine.

## Builds and cards

`CMAKE_CUDA_ARCHITECTURES` picks one target per build tree: `70` (this fork's primary card, CUDA
12.8/12.9 only), `75` (Turing), `86` (default), `89` (the 4080S), `80` (unmeasured compatibility
target) and `120a` (CUDA 13.1+). The tier macros come from `CMakeLists.txt` (`NINFER_TIER_VOLTA` for
70, `NINFER_TIER_AMPERE` for 86/89, `NINFER_TIER_BLACKWELL` for 120a); a change that only helps or
only hurts Volta must be expressed as a tier decision, not a device-wide one. The published image is
`ghcr.io/jimmymax/ninfer-v100`; local image recipes live in `docker/local/`, including
`Dockerfile.sm70.local` (build environment) and the release-runner images.

## Ownership boundaries

- v3 `.ninfer` is the only product artifact; no Python model-inference route or installed C++ SDK.
- Core owns physical primitives and raw transfers; artifact owns framing and materialization; Ops
  own closed mathematics; Models own fixed mathematics, config interpretation and execution
  composition; Program owns mutable state, workspace and CUDA graphs.
- Converter recipes choose sources, formats, packing and per-input activation permissions; the
  loader validates, uploads and binds; native preparation enforces actual Op support. There is no
  whole-artifact capability registry.
- Runtime owns execution contracts, Engine publication policy and serving protocol translation.
  Model code never acquires media or owns transport.

## Change consistency

Project-owned APIs, CLIs, tools, fixtures, reports and documentation do not preserve backward
compatibility: replace behavior and remove superseded aliases, fallbacks and their tests in the
same change. Leave unrelated paths alone. Advertised OpenAI/Anthropic protocol behavior is an
external contract and changes together with its schema tests and `docs/serving.md`.

Keep one current authority per subject; remove temporary plans when the work lands or is abandoned.

## Verification and completion

- Numerical changes state the represented inputs, the independent FP32/FP64 (or exact) oracle, the
  cast/quantization boundaries and the real model shapes qualified; production routes are qualified
  against the oracle, not against another kernel. See `docs/maintainer/op-development.md`.
- Performance claims are measured at the claimed scope: a kernel microbenchmark is not an
  end-to-end improvement, and a whole-model number is not a kernel result. The 2026-11-26/28
  attribution work in `docs/v100/regression-sweep-2026-11-25.md` is the template.
- Kernel-level profiling of the **V100** is not available on this host. The installed `nsys`
  (2026.3.2) ships CUPTI 13.4, which no longer covers `sm_70`: on this card it reports
  `Loaded CUPTI library: …/libcupti.so.13.4`, then `No CUDA events collected` and
  `ActivityFlushAll returned 2: CUPTI_ERROR_INVALID_DEVICE`, so every report ends up with
  `SKIPPED: … does not contain CUDA kernel data`. The same run on the 4080S captures kernels
  normally. Pointing `NSYS_CUPTI_LIBRARY_PATH` at the bundled `libcupti.so.12.9` clears the error but
  keeps only one activity record per run against this driver (580.159.03), so it is not usable for
  attribution; `ncu` 2025.1 does support `sm_70` but both cards refuse it with `ERR_NVGPUCTRPERM`
  (performance counters are restricted to admin on this host). Attribute Volta work through code
  review plus single-variable builds and A/B measurements, and use the 4080S when kernel-level
  evidence is genuinely required. `scripts/check-cuda-profiling.sh` re-runs all three attempts on
  both cards in about 30 seconds; run it after a driver, nsys or image change instead of retrying
  the tools by hand.
- Report honestly: favorable and unfavorable results, regressions, rejected approaches, failed
  attempts and unmeasured aspects all belong in the final reply, and comparisons state the
  baseline, workload, conditions and coverage.

## Regression testing (mandatory before any engine change is finalized)

Every change that touches kernels, ops, the execution path, scheduling or any `src/` code that
affects inference passes a **full artifact sweep on both cards** before it is done. The canonical
set, the modes each artifact runs with, the `--spec` backend per card and the reference numbers are
in [`docs/v100/regression-set.md`](docs/v100/regression-set.md); record each sweep's rows in a
per-date document, `docs/v100/regression-sweep-YYYY-MM-DD.md`, in the row format that file defines.

1. Build the new binary for both tiers (`70` and `89`).
2. Stop the production container on the card under test (`ninfer-v100` on GPU 1,
   `ninfer-4080` on GPU 0); test and production never share a card.
3. Run every artifact in the set with its recorded flags and mode (`--spec mtp` or `dflash2`,
   `--nvfp4-native` where the artifact needs it, `--expert-residency host` and the n-gram table for
   Flash-Next), measuring prefill and decode through the text corpus, not the tiled fixture.
4. Compare against the reference numbers in `regression-set.md`: a start failure, a wrong probe, or
   more than about 10% decode loss is a blocking regression and is investigated before acceptance.
5. Restore the production containers and leave both cards serving.
6. Write the sweep into the per-date document, including the failures and the measurement gaps.

If a change adds an artifact type, it is added to `regression-set.md` in the same change.

## Local operations

Host: 36 cores, 188 GB RAM, GPU 0 = RTX 4080 SUPER (power-limited to 240 W, factory 320 W — do not
compare its absolute rates with other cards' defaults), GPU 1 = Tesla V100-32GB (250 W, the factory
limit). Model artifacts live in `/mnt/data/dockerdata/llama-cpp/models`; the fixtures and corpora
live in `bench/fixtures/` inside the repo. `/mnt/data` is root-writable only, so new directories
there are created through a Docker bind mount.

Build trees live under `/mnt/data/ninfer-build-*` and must be mounted at `/build` inside the build
container (`CMakeCache.txt` records the absolute build directory; mounting the tree elsewhere fails
configuration). The build image has no `git`, so FetchContent cannot clone: point
`-DFETCHCONTENT_SOURCE_DIR_CUTLASS=<tree>/_deps/cutlass-src` at an existing checkout. Header changes
rebuild dozens of translation units and a single `ggml_vec_*.cu` can spend 20–40 minutes in `ptxas`;
for a one-line experiment, backdate the worktree's files (`find -type f -exec touch -d ...`) or
reuse an existing build tree instead of paying a full rebuild.

Python on this host is 3.10 (`python3`); state that interpreter explicitly rather than assuming
3.11. Container images for serving have no entrypoint: the command names `ninfer-serve` first and
the artifact path is positional.

Do not download or regenerate large artifacts unless the task needs it. Select artifacts by explicit
path, never by glob order or modification time.

## Commits

Create commits only when the user asks. Use Conventional Commit subjects with lowercase types
(`feat`, `fix`, `perf`, `bench`, `test`, `build`, `refactor`, `docs`, `chore`). `main` is the shared
branch and is only ever fast-forwarded; push only after an explicit request, and never force-push
`main`. Work in progress belongs in a worktree or a local branch, not in the shared checkout.
