# The regression artifact set

Every regression test of the engine runs this set, on both cards, and records the result in the
per-date sweep document (`docs/v100/regression-sweep-YYYY-MM-DD.md`). The set is the coverage that
distinguishes the kernel routes of the engine; adding an artifact type means adding a row here.

Artifact directory: `/mnt/data/dockerdata/llama-cpp/models/`. Measurements run with
`bench/ninfer_bench` on `bench/fixtures/bench_corpus_text.ids` (64,000 tokens of real text; the
tiled `bench_corpus.ids` gives near-100% acceptance and says nothing about speculation),
`--kv-dtype int8 --prefill-chunk 2048 -pg "1024,512"` (1,024-token prompt, 512 generated tokens),
two measured repetitions after one warmup.

## The set

| # | Artifact | Type | Modes to run | V100 reference (tok/s, accept) | 4080S reference |
|---|---|---|---|---|---|
| 1 | `Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer` | dense GGUF + MTP/DFlash2 | plain, `--spec mtp`, `--spec dflash2`; plain and mtp repeat at `-pg "7051,512"` | 45.15 / 102.65 (74.0%) / 81.97 (72.0%); @7,051 43.63 / 98.35 (72.8%) | 52.03 / 96.73 (41.7%) |
| 2 | `Qwen3.8-27B-GSQ-RCO-IQ3_S-dspine.ninfer` | dense GGUF + dspine drafter | `--spec dflash2` | 81.97 (72.0%) | 93.07 (36.7%) |
| 3 | `Huihui-Qwen3.8-27B-Coder390-EfficientThink-abliterated.Q4_K_M.ninfer` | MoE GGUF + MTP | plain, `--spec mtp` | 40.20 / 77.11 (54.8%) | 37.26 / 111.95 (67.9%) |
| 4 | `Swift-1.5-Qwen3.8-27B-Q4_K_M-ninfer-v3.ninfer` | MoE GGUF + MTP | `--spec mtp` | 86.90 (64.5%) | 36.53 / 119.00 (75.6%) |
| 5 | `orcarouter-Qwen3.8-27B-Uncensored-nvfp4-NInfer.ninfer` | NVFP4 | plain, `--spec mtp` | 34.16 / 88.31 (60.2%) | 32.39 / 26.28 (3.1%) |
| 6 | `Qwen3.8-27B-Coder390-EfficientThink-W4A4-W8A8-MTP-DFlash2.ninfer` | NVFP4 + FP8 (W4A4-W8A8) | `--nvfp4-native` with `--spec dflash2` **and** `--spec mtp` (the faster backend differs per card) | 67.18 (54.5%) / 84.05 (55.5%) | 67.51 (65.1%) / 52.18 (42.5%) |
| 7 | `Ternary-Bonsai-2.5-27B-Uncensored-PQ2_0-mtp.ninfer` | ternary + MTP | `--spec mtp` | 78.70 (26.6%) | 172.15 (53.0%) |
| 8 | `Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP-ninfer-v3.ninfer` | Gemma4 MoE + MTP (the only K=2816/704 MoE shapes, i.e. the spread rows) | plain, `--spec mtp` | 127.73 / 247.98 (92.4%) | 178.32 / 176.39 (29.6%) |
| 9 | `Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-MTP-ninfer-v3.ninfer` | Gemma4 dense + MTP | plain, `--spec mtp` | 28.43 / 89.82 (98.1%) | 31.23 / 119.75 (92.4%) |
| 10 | `Inkling-2-Mini-CHiPS-Abliterated-UD-Q4_K_XL.ninfer` | Inkling-2, GGUF experts | plain, `--spec mtp`, with `/tmp/inkling_corpus.ids` (the 64k corpus filtered to ids below its 201,024-entry vocabulary) | 113.32 (89.0%, its own proposal head) / 114.14 (88.9%) | 187.25 (87.9%) |
| 11 | `flash-next-abl/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-ninfer-v3.ninfer` | Flash-Next + MTP + n-gram, host-resident experts | plain, `--spec mtp`, with `--expert-residency host` and `--ngram-table flash-next-abl/Qwen3.8-Flash-Next-ngram-table-IQ4_NL-ninfer-v3.ninfer` | 41.43 / 40.43 (31.0%) | not measured |

The reference columns are the 2026-11-30 build (V100: the sm_70 build with the wide-T slice loop
and the pre-Ampere MoE spread rows restored; 4080S: the sm_89 build). They are the values a change
must not regress; a new artifact type is added to this table before the change is accepted.

## What a result row looks like

Record each measured case as one row, keeping the bench's `±` spread out of the record and the
acceptance rate verbatim:

| artifact | mode | prefill t/s | decode t/s | accept |
|---|---|---:|---:|---:|
| `Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer` | plain, 1,024 | 955.2 | 45.15 | — |
| `Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer` | mtp4, 1,024 | 946.4 | 102.65 | 74.0% |
| `Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer` | mtp4, 7,051 | 1023.5 | 98.35 | 72.8% |

Write the `--spec` backend in the mode column: one artifact can have different best backends on the
two cards (row 6 does), and the row is not reproducible without it.

The measurement command is the same for every row:

```
docker run --rm --gpus device=<0|1> -e NVIDIA_VISIBLE_DEVICES=<0|1> -e LD_LIBRARY_PATH=/opt/libs \
  -v <bench binary>:/opt/nb:ro -v /tmp/ppl-libs:/opt/libs:ro \
  -v /mnt/data/dockerdata/llama-cpp/models:/models:ro \
  -v <repo>/bench/fixtures:/fixtures:ro \
  nvidia/cuda:12.8.0-cudnn-devel-ubuntu24.04 /opt/nb \
  --weights /models/<artifact> --corpus /fixtures/bench_corpus_text.ids \
  --kv-dtype int8 --prefill-chunk 2048 --repetitions 2 --warmup 1 -pg "1024,512" \
  [--nvfp4-native] [--spec mtp|dflash2 --draft-tokens 4]
```

## Known gaps

- `Qwen3.8-27B-Coder390-EfficientThink-W4A4-MTP-DFlash2.ninfer` (the 4-bit-activation sibling of
  row 6) intermittently raises `target returned a token outside the public token domain` at the
  1,024-token point; reruns pass. It is a rare sampling-boundary bug in
  `src/models/qwen3_5/program/decode.cpp` (`validate_licensed_tokens`), not an artifact defect.
- `orcarouter` and `Gemma4-26B-A4B` accept almost nothing on the 4080S (3.1% and 29.6%); both stay
  in the set so that the regression direction is visible, not because they are deployable there.
- Turing (`sm_75`) routes are compiled but have no host in this set; the 2080 Ti owner verifies
  those runs out of band.
- Kernel-level profiling: the V100 cannot be profiled with the installed Nsight Systems (CUPTI 13.4
  dropped `sm_70`; the 4080S can). `scripts/check-cuda-profiling.sh` re-checks the three attempts
  (default CUPTI, bundled CUPTI 12.9, Nsight Compute) in about 30 seconds, so a driver or toolchain
  change can be re-evaluated instead of rediscovered.
