#!/usr/bin/env python3
"""Draft acceptance on TensorFold: forced answer channel (/v1/completions), temp 0, the bench
prompts; prints tokens per verify round and decode tok/s per prompt from TensorFold's own stats.

usage: drafter_accept.py --base http://127.0.0.1:8888 --tag dflash2 [--max-tokens 400]
"""
import argparse
import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8888")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()
    prompts = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))
    tot_tok = tot_rounds = 0
    tot_s = 0.0
    for p in prompts:
        prompt = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                  f"<|message_user|><|content_text|>{p['prompt']}<|end_message|><|message_model|><|content_text|>")
        body = {"model": "Inkling-2-Mini", "prompt": prompt, "max_tokens": a.max_tokens, "temperature": 0,
                "stop": ["<|end_message|>"]}
        req = urllib.request.Request(f"{a.base}/v1/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=600))
        sp, tf = r.get("speculative", {}), r.get("tensorfold", {})
        tok = r["usage"]["completion_tokens"]
        rounds = sp.get("rounds") or tok
        tot_tok += tok
        tot_rounds += rounds
        tot_s += tf.get("seconds", 0.0)
        print(f"[{a.tag}] {p['id']:16} {tok:4d} tok {rounds:4d} rounds -> {tok / rounds:.2f} tok/round, "
              f"{tf.get('tokens_per_second', 0):.1f} tok/s", flush=True)
    print(f"[{a.tag}] total {tot_tok} tok / {tot_rounds} rounds = {tot_tok / max(1, tot_rounds):.2f} tok/round, "
          f"{tot_tok / max(1e-9, tot_s):.1f} tok/s")


if __name__ == "__main__":
    main()
