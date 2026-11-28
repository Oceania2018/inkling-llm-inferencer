#!/usr/bin/env python3
"""System One latency on the daemon's rank bodies (llm-inference-daemon/bench/assets).

Each run appends a nonce to `state`, so a server-side response cache cannot answer it; prints the
latency of every run and the top-5 ranking of the last one.

usage: bench_systemone.py [--base http://127.0.0.1:8010] [--assets <dir>] [--runs 5] [--model id]
"""
import argparse
import json
import os
import time
import urllib.request

DEFAULT_ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                              "llm-inference-daemon", "bench", "assets")
BODIES = ["rank_example_body_50.json", "rank_real_p299_body.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8010")
    ap.add_argument("--assets", default=DEFAULT_ASSETS)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--model", help="override the body's model id")
    a = ap.parse_args()
    for name in BODIES:
        base = json.load(open(os.path.join(a.assets, name), encoding="utf-8"))
        times, resp = [], None
        for r in range(a.runs):
            body = json.loads(json.dumps(base))
            body["state"] = f"{base['state']} (run {r} {time.time():.0f})"
            if a.model:
                body["model"] = a.model
            req = urllib.request.Request(f"{a.base}/v1/systemone", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            t = time.perf_counter()
            resp = json.load(urllib.request.urlopen(req, timeout=300))
            times.append(time.perf_counter() - t)
        top = [x["key"] for x in resp["answers"]["similar"]["ranking"][:5]]
        warm = sorted(times[1:]) if len(times) > 1 else times
        print(f"{name:28} runs {' '.join(f'{t:.3f}' for t in times)}  median(after first) "
              f"{warm[len(warm) // 2]:.3f}s  top5 {top}")


if __name__ == "__main__":
    main()
