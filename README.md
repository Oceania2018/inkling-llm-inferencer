# inkling-llm-inferencer

Serving [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines,
Apache-2.0 + Model Acceptable Use Policy) on an RTX 5090 with
[velox-inferer](https://github.com/Oceania2018/velox-inferer), as a candidate replacement for
Qwen3.8-27B. See [PLAN.md](PLAN.md) for the port plan and targets.

## Measurement scripts (`bench/`)

All run against any OpenAI-compatible server, temperature 0, stdlib only.

| Script | Measures |
|---|---|
| `bench_decode.py` | single-stream decode tok/s, TTFT and time to first *content* token on `prompts.json` (`--effort` for Inkling's `reasoning_effort`) |
| `quality.py` | 12 tasks (9 auto-graded: arithmetic, logic, JSON, weekday, format, ranking, code run against asserts); `--mode chat\|forced\|qwen` (`forced` = raw `/v1/completions` ending in `<\|message_model\|><\|content_text\|>`) |
| `bench_cua.py` | click grounding on `cua_screen.png` (14 targets, `point_2d` in 0–1000) |

```bash
python bench/quality.py --base http://127.0.0.1:8888/v1 --model Inkling-2-Mini --mode forced --out bench/results/x.json
```

`bench/results/` holds the 2026-11-28 baseline (Qwen3.8-27B on velox vs Inkling on TensorFold).
