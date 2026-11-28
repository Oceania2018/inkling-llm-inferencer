#!/usr/bin/env python3
"""
Qwen3.6 单流推理评测客户端。纯标准库，在 python:3.12-slim 容器里跑，
走 compose 网络直连 llama-server 的 OpenAI 兼容端点。

对每个 prompt 用流式请求测：
  - TTFT       首 token 延迟（从发出请求到收到第一个增量）
  - decode tok/s  纯生成阶段速度 = completion_tokens / (t_end - t_first)
  - total_s    端到端墙钟时间
并保存 reasoning_content / content 全文供人工比对质量。

用法：
  python bench.py --base http://qwen-inferencer:8000/v1 --model qwen3.6-35b-a3b \
                  --tag moe35b-gguf --out /bench/results/moe35b-gguf.json
"""
import argparse
import json
import time
import urllib.request
import urllib.error


EFFORT = None

def stream_one(base, model, prompt, max_tokens, timeout, no_thinking=False):
    """发一条流式请求，返回本条的度量与全文。"""
    payload_obj = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        # 在最后一个 chunk 附带 usage 统计
        "stream_options": {"include_usage": True},
    }
    if no_thinking:
        # 关思考。服务端已用 --default-chat-template-kwargs 默认关，但显式传一遍
        # 保证评测口径不受服务端配置漂移影响。
        payload_obj["chat_template_kwargs"] = {"enable_thinking": False}
    if EFFORT:
        payload_obj.setdefault("chat_template_kwargs", {})["reasoning_effort"] = EFFORT
    body = json.dumps(payload_obj).encode("utf-8")

    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    t_first = None
    t_content = None
    t_end = None
    content_parts = []
    reasoning_parts = []
    usage = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece_c = delta.get("content")
            piece_r = delta.get("reasoning_content") or delta.get("reasoning")
            if piece_c or piece_r:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_end = now
                if piece_c:
                    if t_content is None:
                        t_content = now
                    content_parts.append(piece_c)
                if piece_r:
                    reasoning_parts.append(piece_r)

    if t_first is None:
        # 一个 token 都没生成（异常）
        return {"error": "no tokens generated", "usage": usage}

    prompt_tokens = (usage or {}).get("prompt_tokens")
    completion_tokens = (usage or {}).get("completion_tokens")
    decode_s = max(t_end - t_first, 1e-6)
    ttft = t_first - t0
    total = t_end - t0

    decode_tps = (completion_tokens / decode_s) if completion_tokens else None
    prefill_tps = (prompt_tokens / ttft) if (prompt_tokens and ttft > 0) else None

    return {
        "ttft_s": round(ttft, 3),
        "ttfc_s": round(t_content - t0, 3) if t_content else None,
        "reasoning_chars": len("".join(reasoning_parts)),
        "reasoning_tokens": ((usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "total_s": round(total, 3),
        "decode_s": round(decode_s, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "decode_tps": round(decode_tps, 1) if decode_tps else None,
        "prefill_tps": round(prefill_tps, 1) if prefill_tps else None,
        "reasoning_content": "".join(reasoning_parts),
        "content": "".join(content_parts),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://qwen-inferencer:8000/v1")
    ap.add_argument("--model", default="qwen3.6-35b-a3b")
    ap.add_argument("--tag", required=True, help="配置名，如 moe35b-gguf / moe35b-gguf-0830")
    ap.add_argument("--prompts", default="/bench/prompts.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--warmup", action="store_true", help="正式测量前先打一发（不计入统计），排除冷启动抖动")
    ap.add_argument("--no-thinking", action="store_true", help="发送 chat_template_kwargs.enable_thinking=false（关思考，公平对比）")
    ap.add_argument("--effort", default=None)
    args = ap.parse_args()
    global EFFORT
    EFFORT = args.effort

    with open(args.prompts, encoding="utf-8") as f:
        prompts = json.load(f)

    if args.warmup:
        print(f"[{args.tag}] warmup ...", flush=True)
        try:
            stream_one(args.base, args.model, "你好，请回复 OK。", 64, args.timeout, args.no_thinking)
        except Exception as e:
            print(f"[{args.tag}] warmup 失败（忽略）: {e}", flush=True)

    results = []
    for p in prompts:
        print(f"[{args.tag}] {p['id']} ({p['category']}) ...", end="", flush=True)
        try:
            r = stream_one(args.base, args.model, p["prompt"], args.max_tokens, args.timeout, args.no_thinking)
        except (urllib.error.URLError, TimeoutError) as e:
            r = {"error": str(e)}
        r["id"] = p["id"]
        r["category"] = p["category"]
        results.append(r)
        if "error" in r:
            print(f" ERROR: {r['error']}", flush=True)
        else:
            print(f" {r['decode_tps']} tok/s, TTFT {r['ttft_s']}s, TTFC {r['ttfc_s']}s, reasoning {r['reasoning_chars']} chars, "
                  f"{r['completion_tokens']} tok", flush=True)

    ok = [r for r in results if "error" not in r and r.get("decode_tps")]
    agg = {}
    if ok:
        agg = {
            "n": len(ok),
            "mean_decode_tps": round(sum(r["decode_tps"] for r in ok) / len(ok), 1),
            "mean_ttft_s": round(sum(r["ttft_s"] for r in ok) / len(ok), 3),
            "mean_ttfc_s": round(sum(r["ttfc_s"] or 0 for r in ok) / len(ok), 3),
            "mean_prefill_tps": round(
                sum(r["prefill_tps"] for r in ok if r.get("prefill_tps")) /
                max(1, sum(1 for r in ok if r.get("prefill_tps"))), 1),
            "total_completion_tokens": sum(r["completion_tokens"] for r in ok if r.get("completion_tokens")),
        }

    out = {"tag": args.tag, "model": args.model, "max_tokens": args.max_tokens,
           "aggregate": agg, "results": results}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n[{args.tag}] 汇总: {json.dumps(agg, ensure_ascii=False)}")
    print(f"[{args.tag}] 明细写入 {args.out}", flush=True)


if __name__ == "__main__":
    main()
