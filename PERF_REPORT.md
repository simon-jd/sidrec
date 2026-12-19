# Full-catalog SASRec evaluation on CPU

Median wall time to rank all **22,363** Beauty test users against **12,101** items fell from **1.772 s to 1.222 s** (−31.0%). Pooled evaluation throughput rose 44.7%. Both revisions produced identical final-state and target-rank digests and the same reported metrics.

## Reproduce

Run from a full clone on CPU with `curl` and `uv` available, using a new output path.

```sh
uv run --frozen --python 3.12 python scripts/beauty_replay.py 06813de39c585766faf0c1a6415c5803b2a36dc1 4f8db299d015032ca842bbffe4fb65ddc75dbdf5 --output data/beauty-reproduced.json
```

The runner downloads the public Beauty 2014 5-core file when missing and checks SHA-256 before constructing the chronological split. The 198,502 interactions produce 22,363 complete test histories. A shared seed-0 checkpoint is prepared with one epoch of full-softmax training. It creates a fixed ranking workload and carries no converged model quality claim. Each measured worker uses PyTorch 2.15.0, six intra-op threads, one inter-op thread and FP32. SASRec uses two layers, two heads and width 64. The model keeps the full 50-position absolute window, causal attention, whole item table, history exclusion and target tie policy.

One full 2,048-user chunk warms the process. The timer covers all 11 chunks including the final 1,883 users, then rank concatenation and metrics. Data download, model preparation and extra correctness passes are outside timing. A second call through the public evaluator checks the instrumentation. A dense pass must match every final state bit for bit.

[Raw observations](results/beauty-cpu-replay.json) include exact source revisions, profiles and repeat-level results. The runner extracts the requested Git trees and launches a fresh process with `PYTHONHASHSEED=0` for each observation on Apple M3 Pro (6 performance and 6 efficiency cores, 36 GB), macOS 27.0.1 (26A434), CPython 3.12.14 (Clang 22.1.3). Six pairs alternate order at unchanged load. Each process has a separate warmup and untimed output checks. The two profile runs are excluded from these statistics.

| Metric | Before `06813de` | After `4f8db29` | Change |
| --- | ---: | ---: | ---: |
| Median wall time (s) | 1.772 | 1.222 | -31.0% |
| Sample SD (s) | 0.122 | 0.160 | +31.1% |
| P50 (s) | 1.747 | 1.158 | -33.7% |
| P95 / P99 / P99.9 (s) | 1.960 | 1.448 | -26.1% |
| Pooled users/s | 12,616.7 | 18,251.2 | +44.7% |
| Median CPU time (s) | 5.279 | 4.494 | -14.9% |
| Median peak RSS (MiB) | 933.2 | 932.4 | -0.1% |
| Chunk P50 (ms) | 160.17 | 107.85 | -32.7% |
| Chunk P95 (ms) | 181.15 | 146.85 | -18.9% |
| Chunk P99 (ms) | 260.59 | 198.40 | -23.9% |
| Chunk P99.9 (ms) | 260.59 | 198.40 | -23.9% |

The candidate was faster in 6 of six pairs (two-sided exact sign test p = 0.03125, assuming independent pairs). Percentiles use nearest rank. With six complete jobs per revision P95, P99 and P99.9 all equal the observed maximum. They are descriptive, with too few jobs for rare-tail estimates. Stage medians can differ from the median total. RSS is the process lifetime high-water mark.

Chunk percentiles pool 66 chunks per revision. P99 and P99.9 are the observed maximum. The complete-job columns and the chunk columns describe different operations.

## Profile and implementation

The baseline encoder consumed 1.486 of 1.841 seconds (80.8%) in a separate stage-timed run. Ranking only uses the final query. Padded keys cannot contribute to any other query and the feed-forward layers act independently on each position. The hypothesis was to skip projection work for permanently masked positions and unused final-layer outputs while preserving all attention context.

CPU evaluation now packs valid positions plus the final query for intermediate projections. The last block projects only the final query. Attention, key masking and positions keep their original shapes. Small batches, irregular widths, gradient-enabled code and training retain dense behavior. On the same profile the encoder used 0.958 s, followed by 0.297 s in exact rank extraction.

A fully compact GELU prototype changed low-order FP32 bits on this CPU. It was discarded. The retained implementation scatters projected activations back into the original dense layout for GELU and gathers the live results. That extra buffer and continued full-window attention bound further savings. Dense histories have less work to remove. Backend-specific kernels can differ, so the replay enforces exact equality on every host.

## Verification

Fourteen ID-model tests passed, including internal holes, all-padding histories, exact terminal states and logits, dense GELU inputs and seeded training gradients. Lint and formatting passed. The broader local run passed 110 tests with eight skips. One HSTU distributed-gradient assertion failed on this Mac. The unchanged baseline reproduced exactly the same maximum absolute error of 6.35e−6. No tolerance was widened. On macOS the full test process used the Torch library directory in `DYLD_LIBRARY_PATH` so that FAISS and Torch shared one OpenMP runtime.

```sh
uv run --frozen python -m pytest -q tests/test_id_models.py
```
