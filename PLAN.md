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
| System One 8×50 candidates | ~1.1 s | < 1 s |

Every velox PR re-measures the 27B rows above; any regression blocks the merge.

## Reference numbers (TensorFold, same card)

Inkling forced no-reasoning: TTFC 0.047 s, 7/9; decode 140–310 tok/s by prompt; DFlash2
3.14 tokens/round. Per verify round ~13 ms vs a ~3 ms bandwidth floor (27B on velox: ~15 ms vs
~6.7 ms) — the headroom this port is after.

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
