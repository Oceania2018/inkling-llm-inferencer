#!/usr/bin/env python3
"""Quality + latency check: Inkling with reasoning (chat, effort none) vs forced no-reasoning
(raw /v1/completions ending in <|message_model|><|content_text|>), or any OpenAI chat server
(e.g. Qwen3.8-27B with thinking off). Temperature 0, streaming, stdlib only.

usage: quality.py --base URL --model NAME --mode {chat,forced,qwen} --out FILE
"""
import argparse, json, os, re, subprocess, sys, tempfile, time, urllib.request

BENCH = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json"), encoding="utf-8"))
EXTRA = [
    {"id": "arith", "prompt": "计算 37×43 + 2^10 − 3^5，只输出最终整数，不要任何其他文字。"},
    {"id": "logic", "prompt": "甲比乙高，丙比甲高，丁比乙矮。四个人里谁最矮？只回答名字。"},
    {"id": "json_extract", "prompt": "从这句话中抽取信息，只输出 JSON（键为 name, city, age，age 为整数），不要代码块标记：'我叫王磊，今年 34 岁，住在杭州。'"},
    {"id": "weekday", "prompt": "2024 年 3 月 1 日是星期五，那么 2024 年 3 月 31 日是星期几？只回答星期几。"},
    {"id": "format_lines", "prompt": "列出三种水果，每行一个，不要编号，不要任何其他文字。"},
    {"id": "rank_best", "prompt": "用户问题：如何在 Python 中把一个列表原地反转？\n候选回答：\nA. 使用 sorted(lst, reverse=True)\nB. 调用 lst.reverse()\nC. 使用 lst[::-1] 赋值给新变量\nD. 调用 reversed(lst) 并打印\n哪一个最符合“原地反转”？只输出字母。"},
    {"id": "rank_scores", "prompt": "给下面 4 条客服回复按“是否解决了用户问题：快递三天没更新怎么办”打分（0-10 的整数），只输出 JSON 对象，键为 A/B/C/D：\nA. 您好，已为您联系快递公司核实，今天下午 5 点前回电告知结果。\nB. 感谢您的耐心。\nC. 快递有时会延迟，请再等等。\nD. 已为您申请补发，并附上新的单号 SF123456，预计后天送达。"},
]
CHECKS = {
    # tolerate LaTeX / Markdown around the number: \boxed{3\text{小时}}, **3** 小时
    "math_reasoning": lambda t: bool(re.search(r"(?<![\d/.])3(?:\s|\*|\\text\{|\{|\})*\s*(小时|h)", t)),
    "arith": lambda t: t.strip().strip("。.") == "2372",
    "logic": lambda t: t.strip().strip("。.") == "丁",
    "json_extract": lambda t: _json_ok(t),
    "weekday": lambda t: "日" in t.strip() or "天" in t.strip(),
    "format_lines": lambda t: len([l for l in t.strip().splitlines() if l.strip()]) == 3 and not re.search(r"\d|[、.)]\s", t),
    "rank_best": lambda t: t.strip().strip("。.") .upper() == "B",
    "rank_scores": lambda t: _scores_ok(t),
}


def _json_ok(t):
    try:
        d = json.loads(t.strip())
        return d.get("name") == "王磊" and d.get("city") in ("杭州", "杭州市") and d.get("age") == 34
    except Exception:
        return False


def _scores_ok(t):
    try:
        d = json.loads(t.strip().removeprefix("```json").removesuffix("```").strip())
        return d["D"] >= d["A"] > d["C"] >= d["B"] or (d["D"] >= d["A"] and min(d["A"], d["D"]) > max(d["B"], d["C"]))
    except Exception:
        return False


def code_ok(text):
    """Run the model's merge_intervals against our own asserts."""
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    src = next((b for b in blocks if "def merge_intervals" in b), None)
    if not src:
        return False
    src = src.split("if __name__")[0]
    test = src + "\n" + "\n".join([
        "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]",
        "assert merge_intervals([]) == []",
        "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]",
        "assert merge_intervals([[5,6],[1,2]]) == [[1,2],[5,6]]",
        "print('PASS')"])
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(test)
    try:
        r = subprocess.run([sys.executable, "-I", f.name], capture_output=True, text=True, timeout=20)
        return "PASS" in r.stdout
    except Exception:
        return False


def latin_ratio(text):
    """Share of letters that are Latin, outside code blocks / inline code (language-mixing signal)."""
    t = re.sub(r"```.*?```", "", text, flags=re.S)
    t = re.sub(r"`[^`]*`", "", t)
    latin = len(re.findall(r"[A-Za-z]", t))
    cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
    return round(latin / max(1, latin + cjk), 3)


def stream(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = None; firstc = None; content = []; reasoning = []; usage = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            try:
                ch = json.loads(p)
            except json.JSONDecodeError:
                continue
            usage = ch.get("usage") or usage
            for c in ch.get("choices") or []:
                d = c.get("delta") or {}
                piece_c = d.get("content") if "delta" in c else c.get("text")
                piece_r = d.get("reasoning_content") or d.get("reasoning")
                now = time.perf_counter()
                if piece_c or piece_r:
                    first = first or now
                if piece_c:
                    firstc = firstc or now
                    content.append(piece_c)
                if piece_r:
                    reasoning.append(piece_r)
    t1 = time.perf_counter()
    text = "".join(content).replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "")
    ct = (usage or {}).get("completion_tokens")
    return {"text": text, "reasoning": "".join(reasoning), "ttft_s": round((first or t1) - t0, 3),
            "ttfc_s": round((firstc or t1) - t0, 3), "total_s": round(t1 - t0, 3), "completion_tokens": ct,
            "decode_tps": round(ct / max(1e-6, t1 - (first or t1)), 1) if ct else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["chat", "forced", "qwen"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for item in BENCH + EXTRA:
        msg = item["prompt"]
        if a.mode == "forced":
            prompt = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                      f"<|message_user|><|content_text|>{msg}<|end_message|><|message_model|><|content_text|>")
            body = {"model": a.model, "prompt": prompt, "max_tokens": 2000, "temperature": 0, "stream": True,
                    "stop": ["<|end_message|>"], "stream_options": {"include_usage": True}}
            r = stream(f"{a.base}/completions", body)
        else:
            kw = {"enable_thinking": False}
            if a.mode == "chat":
                kw["reasoning_effort"] = "none"
            body = {"model": a.model, "messages": [{"role": "user", "content": msg}], "max_tokens": 4000,
                    "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                    "chat_template_kwargs": kw}
            r = stream(f"{a.base}/chat/completions", body)
        iid = item["id"]
        if iid == "code_generation":
            ok = code_ok(r["text"])
        elif iid in CHECKS:
            ok = CHECKS[iid](r["text"])
        else:
            ok = None  # judged by reading
        r.update(id=iid, ok=ok, chars=len(re.sub(r"\s", "", r["text"])), latin_ratio=latin_ratio(r["text"]),
                 reasoning_chars=len(r["reasoning"]))
        rows.append(r)
        print(f"{iid:16} ok={str(ok):5} ttfc={r['ttfc_s']:.2f}s total={r['total_s']:.2f}s tok={r['completion_tokens']} "
              f"{r['decode_tps']} tok/s chars={r['chars']} latin={r['latin_ratio']} think={r['reasoning_chars']}ch", flush=True)
    graded = [r for r in rows if r["ok"] is not None]
    summary = {"mode": a.mode, "passed": f"{sum(r['ok'] for r in graded)}/{len(graded)}",
               "mean_ttfc_s": round(sum(r["ttfc_s"] for r in rows) / len(rows), 3),
               "mean_total_s": round(sum(r["total_s"] for r in rows) / len(rows), 3)}
    json.dump({"summary": summary, "rows": rows}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
