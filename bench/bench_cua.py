#!/usr/bin/env python3
"""Computer-use 屏幕定位评测：对每条自然语言点击指令，让模型输出单个点击点(point_2d,
归一化 0-1000)，换算回像素后判断是否落在目标元素 bbox 内（= 点击命中）。
统计总命中率、按目标大小分档的命中率、命中时的中心误差、延迟。纯标准库。"""
import argparse
import base64
import json
import re
import time
import urllib.request

PROMPT = (
    "你是屏幕操作助手。在这张界面截图中，定位用户下一步要点击的目标，"
    '只输出一个 JSON 对象：{{"point_2d":[x,y]}}，其中 x,y 是点击位置、归一化到 0-1000 的整数。'
    "不要输出任何解释或多余文字。\n要点击的目标：{instr}"
)


def data_url(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


def parse_point(text, W, H):
    """从回复里抽出点击点，返回像素坐标 (x,y) 或 None。兼容 point_2d / bbox_2d / 裸坐标。"""
    m = re.search(r'"?point_2d"?\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]', text)
    if m:
        x, y = int(m.group(1)), int(m.group(2))
        return x / 1000 * W, y / 1000 * H
    m = re.search(r'"?bbox_2d"?\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]', text)
    if m:
        x1, y1, x2, y2 = (int(g) for g in m.groups())
        return (x1 + x2) / 2 / 1000 * W, (y1 + y2) / 2 / 1000 * H
    nums = re.findall(r"\d+", text)
    if len(nums) >= 2:
        return int(nums[0]) / 1000 * W, int(nums[1]) / 1000 * H
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--effort", default=None)
    args = ap.parse_args()

    meta = json.load(open(args.truth, encoding="utf-8"))
    W, H = meta["width"], meta["height"]
    img = data_url(args.image)

    results = []
    for el in meta["elements"]:
        kw = {"enable_thinking": False}
        if args.effort: kw["reasoning_effort"] = args.effort
        body = json.dumps({
            "model": args.model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": PROMPT.format(instr=el["instruction"])},
                {"type": "image_url", "image_url": {"url": img}},
            ]}],
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": kw,
        }).encode("utf-8")
        req = urllib.request.Request(f"{args.base}/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            dt = round(time.perf_counter() - t0, 2)
            msg = obj["choices"][0]["message"]
            text = msg.get("content") or ""
            rlen = len(msg.get("reasoning_content") or msg.get("reasoning") or "")
            ctok = (obj.get("usage") or {}).get("completion_tokens")
            pt = parse_point(text, W, H)
        except Exception as e:
            results.append({"label": el["label"], "size": el["size"], "hit": False,
                            "error": str(e), "pred_px": None})
            print(f"  [{el['size']:6}] {el['label']:12} ERROR {e}")
            continue

        x1, y1, x2, y2 = el["bbox_px"]
        hit = pt is not None and x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        cerr = round(((pt[0] - cx) ** 2 + (pt[1] - cy) ** 2) ** 0.5, 1) if pt else None
        results.append({
            "label": el["label"], "size": el["size"], "instruction": el["instruction"],
            "bbox_px": el["bbox_px"], "pred_px": [round(pt[0]), round(pt[1])] if pt else None,
            "hit": hit, "center_err_px": cerr, "latency_s": dt, "raw": text.strip()[:120], "reasoning_chars": rlen, "completion_tokens": ctok,
        })
        print(f"  [{el['size']:6}] {el['label']:12} {'HIT ' if hit else 'MISS'} "
              f"pred={results[-1]['pred_px']} err={cerr}px {dt}s think={rlen}ch tok={ctok}")

    n = len(results)
    hits = [r for r in results if r["hit"]]
    by_size = {}
    for sz in ("small", "medium", "large"):
        grp = [r for r in results if r["size"] == sz]
        gh = [r for r in grp if r["hit"]]
        if grp:
            by_size[sz] = f"{len(gh)}/{len(grp)}"
    mean_err = (round(sum(r["center_err_px"] for r in hits) / len(hits), 1)
                if hits else None)
    mean_lat = round(sum(r.get("latency_s", 0) for r in results if "latency_s" in r) /
                     max(1, sum(1 for r in results if "latency_s" in r)), 2)

    summary = {"tag": args.tag, "model": args.model,
               "hit_rate": f"{len(hits)}/{n}",
               "hit_rate_pct": round(100 * len(hits) / n, 1),
               "by_size": by_size, "mean_center_err_px_on_hits": mean_err,
               "mean_latency_s": mean_lat}
    json.dump({"summary": summary, "results": results},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[{args.tag}] 命中率 {summary['hit_rate']} ({summary['hit_rate_pct']}%), "
          f"分档 {by_size}, 命中中心误差 {mean_err}px, 平均延迟 {mean_lat}s")


if __name__ == "__main__":
    main()
