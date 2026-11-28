# Inkling 2 Mini on velox — port plan

Goal: serve `thinkingmachines/Inkling-2-Mini` from velox on one RTX 5090 faster than Qwen3.8-27B
(velox + DSpine) at equal answer quality, **without changing Qwen3.8-27B's performance**.

## Success criteria

| | Qwen3.8-27B today (velox, 2026-11-28) | Inkling target |
|---|---|---|
| Single-stream decode, `bench/bench_decode.py`, temp 0 | 271.5 tok/s mean | > 300, stretch 430+ |
| Time to first content token | 0.04 s | ≤ 0.05 s (forced answer channel) |
| `bench/quality.py` auto-graded | 7/9 (+ writing by reading) | ≥ 7/9 |
| CUA `bench/bench_cua.py`, 1280 vision tokens | 14/14, 3.5 px, 0.25 s/step | 14/14, ≤ 0.25 s |
| System One, `bench/bench_systemone.py` (daemon `bench/assets`: `rank_example_body_50.json`, `rank_real_p299_body.json`, 50 candidates each) | 0.15 s / 0.25 s cold | ≤ 0.15 s / ≤ 0.25 s, same top-5 |

Every velox PR re-measures the 27B rows above; any regression blocks the merge.

## Reference numbers (TensorFold, same card)

Inkling forced no-reasoning: TTFC 0.047 s, 7/9; decode 140–310 tok/s by prompt; DFlash2
3.14 tokens/round. Per verify round ~13 ms vs a ~3 ms bandwidth floor (27B on velox: ~15 ms vs
~6.7 ms) — the headroom this port is after.

## Status (2026-11-28)

- Phase 1 done: contract in velox `docs/inkling2.md`, validated by `ref/inkling_ref.py` (564/571 vs
  TensorFold exact, 100% on 1.5k / 9.3k-token prompts).
- Phase 2 done on velox branch `feat/inkling2`: 8 `ink_*` ops (CPU oracle, portable CUDA,
  conformance; selftest 866 passed / 0 failed) and `velox_models::inkling2` +
  `velox inkling --check` → 564/571 on the GPU, identical to the PyTorch reference; one token at a
  time matches 256-token chunks.
- Drafter: DFlash2 2.71 tok/round (198.9 tok/s) vs the native DSpark 1.56 (147.8 tok/s) on
  TensorFold, same greedy outputs (`bench/drafter_accept.py`). Port DFlash2 first; Chinese prose
  accepts only ~2 tok/round, the case for a DSpine-class drafter later.
- Phase 5 started (velox fd96552, `perf(inkling2)`): decode replays one CUDA graph per step;
  warp-parallel routing, one-pass residual mixes, per-pair expert GEMVs. Greedy decode 89.9 tok/s
  (from 17.7 with graphs alone), output and 564/571 agreement unchanged. Next per ncu: unembed is
  0.69 ms/token in bf16 (→ FP8/NVFP4), ~2,900 kernels/token (fuse gates, norms, convs), attention
  without a split over keys (slow at long context; 9.3k-token prefill 15.6 s), bf16 dense weights.

## Phases

1. **Contract** — `velox-inferer/docs/inkling2.md` (done): the exact math from transformers.
2. **Oracle** — CPU reference forward for the text model in velox (`velox_models::inkling2`, f32),
   new ops with CPU references + portable CUDA kernels + conformance cases. Golden logits from the
   real checkpoint (dequantised) on a few prompts; greedy tokens must match TensorFold `draft:false`.
3. **Weights** — `velox convert` of the HF checkpoint into a dedicated `.vi` artifact: experts in the
   kernel's layout (gate/up de-interleaved and fused, global scale folded), loop weights stored once.
4. **Generate** — `velox generate` path (like `qwen4_exp`): prefill chunks + decode, 48 slots of
   KV/conv state, forced answer channel in the chat template. Correctness against phase 2.
5. **Speed** — fused MoE decode/verify kernels (NVFP4 + MXFP8), sliding-window attention with bias
   and sinks, CUDA graphs; speculative decoding (DFlash2 first, then a DSpine-class drafter).
6. **Serve** — engine/serve behind a model trait (Qwen path untouched), context store snapshots,
   daemon `Framework`/model wiring, compose service here.
7. **Vision, System One** — PE-Lang ViT (1280 tokens), S1 scoring.

## Layout

- `bench/` — the measurement scripts used for the 2026-11-28 comparison and their results.
- `reference/` — upstream reference implementations (not committed; `scripts/fetch-reference.sh`).
