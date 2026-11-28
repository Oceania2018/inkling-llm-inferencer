#!/usr/bin/env python3
"""Independent PyTorch reference of the Inkling 2 Mini text model, written from
velox-inferer/docs/inkling2.md (not from transformers' code), used to

  1. validate that contract against another implementation (TensorFold), and
  2. produce golden logits for velox's conformance on the real checkpoint.

Full-sequence forward (no cache): every conv / attention sees the whole prefix, which is the
definition a cached engine must reproduce. f32 math; bf16 weights are upcast per use; experts stay
packed (NVFP4 / MXFP8) on the device and are dequantised only when selected.

usage (inside a CUDA PyTorch container, ~21 GB of VRAM):
  python -I inkling_ref.py --model /models/ink --tokens 200002,200004,... [--out logits.pt]
  python -I inkling_ref.py --model /models/ink --check sequences.json      # teacher-forced agreement
"""
import argparse
import json
import math

import torch
import torch.nn.functional as F
from safetensors import safe_open

H = 2304
N_HEADS, N_KV, HD = 24, 8, 128
D_REL, EXTENT = 16, 1024
WINDOW = 1024
N_EXP, TOP_K, EXP_W = 128, 8, 1152
FULL = {5, 11, 17, 23}
LOOP_START, LOOP_END, PASSES = 6, 18, 3
VOCAB_OUT = 200058
EPS = 1e-6
QK_CLIP, REL_CLIP = 22.627416997969522, 8.0
DEV = "cuda"

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=DEV)


class Weights:
    def __init__(self, path):
        self.f = safe_open(f"{path}/model-00001-of-00001.safetensors", framework="pt", device=DEV)
        self.keys = set(self.f.keys())
        self.cache = {}

    def __call__(self, name):
        name = "model.llm." + name
        if name not in self.cache:
            self.cache[name] = self.f.get_tensor(name)
        return self.cache[name]

    def has(self, name):
        return "model.llm." + name in self.keys


def plain_rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)


def rms(x, w):
    return plain_rms(x) * w.float()


def lin(x, w):
    return x @ w.float().T


def l2clip(x, c):
    n = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (c / (n + 1e-6)).clamp(max=1.0)


def tau(pos):
    return 1.0 + 0.1 * torch.log(((pos + 1).float() / 8192.0).clamp(min=1.0))


def mix(q, blocks, h):
    """Attention residual: softmax over normalised [blocks..., h] with learned queries q [n_q, H]."""
    stack = plain_rms(torch.stack(blocks + [h], dim=1))          # [T, n, H]
    q = q.float().view(-1, H)                                     # [n_q, H]
    att = torch.softmax(torch.einsum("qh,tnh->tqn", q, stack) / math.sqrt(H), dim=-1)
    return torch.einsum("tqn,tnh->tqh", att, stack).unbind(1)    # n_q tensors [T, H]


def static_conv(z, w):
    """(sum_j w[:, j] z[t-3+j] + z[t]) / sqrt(5); w [C, 1, 4]."""
    out = F.conv1d(z.T.unsqueeze(0), w.float(), padding=3, groups=z.shape[1])[0, :, : z.shape[0]].T
    return (out + z) / math.sqrt(5.0)


def dynamic_conv(z, x, static_w, proj):
    """Per-token taps static_w[lag, c] + proj(x)[head(c), lag]; (sum + z) / 3."""
    T, C = z.shape
    dyn = lin(x, proj).view(T, N_KV, 1, 4)                        # [T, heads, 1, lag]
    w = static_w.float().T.reshape(N_KV, C // N_KV, 4) + dyn      # [T, heads, C/heads, lag]
    zp = F.pad(z, (0, 0, 3, 0))                                   # [T + 3, C]
    lagged = torch.stack([zp[3 - lag: 3 - lag + T] for lag in range(4)], dim=-1)  # [T, C, lag]
    out = (lagged.view(T, N_KV, C // N_KV, 4) * w).sum(-1).reshape(T, C)
    return (out + z) / 3.0


def attention(W, l, xq, xk, xv, pos):
    p = f"layers.{l}.attn."
    full = l in FULL
    T = xq.shape[0]
    q = lin(xq, W(p + "wq_du.weight")).view(T, N_HEADS, HD) * W(p + "q_l2_clip.scale").float()
    q = l2clip(q, QK_CLIP)
    r = lin(xq, W(p + "wr_du.weight")).view(T, N_HEADS, D_REL) * W(p + "rel_l2_clip.scale").float()
    r = l2clip(r, REL_CLIP)
    if full:
        t = tau(pos)[:, None, None]
        q, r = q * t, r * t
    k = lin(xk, W(p + "wk_dv.weight"))
    v = lin(xv, W(p + "wv_dv.weight"))
    if full:
        k = dynamic_conv(k, xk, W(p + "k_sconv.static_w"), W(p + "k_sconv.weight_proj"))
        v = dynamic_conv(v, xv, W(p + "v_sconv.static_w"), W(p + "v_sconv.weight_proj"))
    else:
        k = static_conv(k, W(p + "k_sconv.weight"))
        v = static_conv(v, W(p + "v_sconv.weight"))
    k = l2clip(k.view(T, N_KV, HD), QK_CLIP)
    v = plain_rms(v.view(T, N_KV, HD))

    rel = torch.einsum("thd,de->the", r, W(p + "rel_logits_proj.proj").float())   # [T, heads, E]
    kk = k.repeat_interleave(N_HEADS // N_KV, dim=1)                               # [S, heads, HD]
    vv = v.repeat_interleave(N_HEADS // N_KV, dim=1)
    sink_all = lin(xq, W(p + "attn_sink_proj.weight")).T.unsqueeze(-1)             # [heads, T, 1]
    a = torch.empty(T, N_HEADS, HD, device=DEV)
    CH = 512                                                    # query chunks bound memory at long T
    for t0 in range(0, T, CH):
        t1 = min(T, t0 + CH)
        dist = pos[t0:t1, None] - pos[None, :]                                     # [t, S]
        inside = (dist >= 0) & (dist < EXTENT)
        idx = dist.clamp(0, EXTENT - 1)
        bias = torch.gather(rel[t0:t1].permute(1, 0, 2), 2, idx.unsqueeze(0).expand(N_HEADS, -1, -1))
        bias = bias.masked_fill(~inside, 0.0)                                      # [heads, t, S]
        logits = torch.einsum("thd,shd->hts", q[t0:t1], kk) / math.sqrt(HD) + bias
        allowed = dist >= 0
        if not full:
            allowed &= dist < WINDOW
        logits = logits.masked_fill(~allowed, float("-inf"))
        probs = torch.softmax(torch.cat([logits, sink_all[:, t0:t1]], dim=-1), dim=-1)[..., :-1]
        a[t0:t1] = torch.einsum("hts,shd->thd", probs, vv)
    a = a.reshape(T, N_HEADS * HD)
    a = a * torch.sigmoid(lin(xq, W(p + "gate_attn.weight")))
    return lin(a, W(p + "wo_ud.weight"))


def dequant(W, l, which, e):
    p = f"layers.{l}.mlp.experts.{which}_weight"
    w, s = W(p)[e], W(p + "_scale")[e]
    if W.has(p + "_amax"):                                                         # NVFP4
        vals = torch.stack([E2M1[(w & 15).long()], E2M1[(w >> 4).long()]], dim=-1).reshape(w.shape[0], -1)
        vals = vals.view(w.shape[0], -1, 16) * s.view(torch.float8_e4m3fn).float().unsqueeze(-1)
        g = W(p + "_amax")[e].float() / W(p + "_outer_scale_denominator")[0].float()
        return vals.reshape(w.shape[0], -1) * g
    vals = w.view(torch.float8_e4m3fn).float().view(w.shape[0], -1, 32)            # MXFP8
    return (vals * torch.exp2(s.float() - 127.0).unsqueeze(-1)).reshape(w.shape[0], -1)


def moe(W, l, x, trace=None):
    p = f"layers.{l}.mlp."
    s = torch.sigmoid(lin(x, W(p + "gate.weight")))
    idx = torch.topk(s + W(p + "gate.bias").float(), TOP_K, dim=-1).indices
    wts = torch.gather(s, 1, idx)
    wts = 8.0 * wts / (wts.sum(-1, keepdim=True) + 1e-20)
    if trace is not None:
        trace.append(idx.cpu())
    y = torch.zeros_like(x)
    for e in idx.unique().tolist():
        tok, slot = (idx == e).nonzero(as_tuple=True)
        w13 = dequant(W, l, "w13", e)
        gate, up = w13[0::2], w13[1::2]
        xs = x[tok]
        g, u = xs @ gate.T, xs @ up.T
        act = 4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g) * 25.0 * torch.tanh(u / 25.0)
        y.index_add_(0, tok, (act @ dequant(W, l, "w2", e).T) * wts[tok, slot, None])
    return y


def message_gate(W, l, which, h, m):
    p = f"layers.{l}.controllers.{which}."
    z = lin(torch.cat([plain_rms(h), plain_rms(m)], dim=-1), W(p + "down_weight"))
    return (1.0 - torch.tanh(lin(z, W(p + "forget_weight")))) * h + torch.tanh(lin(z, W(p + "gain_weight"))) * m


def layer(W, l, h, B, pos, msgs=None):
    full = l in FULL
    if l == 0:
        a = (h,)
    else:
        a = mix(W(f"attn_res.attn_queries.{l - 1}"), B, h)
    if full:
        aq, ak, av = a
    else:
        aq = ak = av = a[0]
    if msgs is not None:
        aq = message_gate(W, l, "attn", aq, msgs[0])
        ak = message_gate(W, l, "k", ak, msgs[1])
        av = message_gate(W, l, "v", av, msgs[2])
    if full:
        aq = rms(aq, W(f"layers.{l}.q_input_norm.weight"))
        ak = rms(ak, W(f"layers.{l}.k_input_norm.weight"))
        av = rms(av, W(f"layers.{l}.v_input_norm.weight"))
    else:
        n = W(f"layers.{l}.attn_norm.weight")
        aq, ak, av = rms(aq, n), rms(ak, n), rms(av, n)
    y = static_conv(attention(W, l, aq, ak, av, pos), W(f"layers.{l}.attn_sconv.weight"))
    if l % 6 == 0:
        B = B + [h]
        r = y
    else:
        r = h + y
    m = mix(W(f"attn_res.mlp_queries.{l}"), B, r)[0]
    if msgs is not None:
        m = message_gate(W, l, "mlp", m, msgs[3])
    y2 = static_conv(moe(W, l, rms(m, W(f"layers.{l}.mlp_norm.weight"))), W(f"layers.{l}.mlp_sconv.weight"))
    return r + y2, B


def forward(W, tokens, taps=None):
    """Returns softcapped logits [T, 200058]; `taps` (list) collects the input of every layer slot."""
    tokens = torch.tensor(tokens, device=DEV)
    pos = torch.arange(len(tokens), device=DEV)
    h = rms(W("embed.weight")[tokens].float(), W("embed_norm.weight"))
    B = []
    tap = (lambda x: taps.append(x)) if taps is not None else (lambda x: None)
    for l in range(LOOP_START):
        tap(h)
        h, B = layer(W, l, h, B, pos)
    pre_h, pre_B = h, B
    n_pre = len(pre_B)
    qs = W("middle_cycle_cross_pass_queries").float().view(-1, 2, H)      # rows: q, mlp
    kvs = W("middle_cycle_cross_pass_kv_queries").float().view(-1, 2, H)  # rows: k, v
    Q = torch.stack([qs[:, 0], kvs[:, 0], kvs[:, 1], qs[:, 1]], dim=1)     # [12, 4, H]: q, k, v, mlp
    for k in range(PASSES):
        if k > 0:
            prev_B, prev_h = B[n_pre + 1:], h
            h, B = pre_h, pre_B
        for i, l in enumerate(range(LOOP_START, LOOP_END)):
            tap(h)
            msgs = mix(Q[i], prev_B, prev_h) if k > 0 else None
            h, B = layer(W, l, h, B, pos, msgs)
    for l in range(LOOP_END, 24):
        tap(h)
        h, B = layer(W, l, h, B, pos)
    out = rms(mix(W("attn_res.output_query"), B, h)[0], W("norm.weight"))
    logits = lin(out, W("unembed.weight")[:VOCAB_OUT])
    return 30.0 * torch.tanh(logits / 30.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/ink")
    ap.add_argument("--tokens", help="comma-separated prompt token ids")
    ap.add_argument("--check", help="JSON [{prompt_ids:[...], output_ids:[...]}]: teacher-forced top-1 agreement")
    ap.add_argument("--out")
    a = ap.parse_args()
    W = Weights(a.model)
    with torch.no_grad():
        if a.tokens:
            ids = [int(t) for t in a.tokens.split(",")]
            logits = forward(W, ids)
            top = torch.topk(logits[-1], 5)
            print("next top5:", list(zip(top.indices.tolist(), [round(v, 3) for v in top.values.tolist()])))
            if a.out:
                torch.save({"tokens": ids, "logits": logits.cpu()}, a.out)
        if a.check:
            total = agree = 0
            for item in json.load(open(a.check)):
                ids = item["prompt_ids"] + item["output_ids"]
                logits = forward(W, ids)
                n = len(item["prompt_ids"])
                pred = logits[n - 1: len(ids) - 1].argmax(-1).cpu().tolist()
                ok = sum(p == t for p, t in zip(pred, item["output_ids"]))
                first_miss = next((i for i, (p, t) in enumerate(zip(pred, item["output_ids"])) if p != t), None)
                lp = torch.log_softmax(logits[n - 1: len(ids) - 1], -1)
                margin = None
                if first_miss is not None:
                    row = lp[first_miss]
                    margin = round((row.max() - row[item["output_ids"][first_miss]]).item(), 4)
                print(f"{item.get('id', '?'):16} {ok}/{len(pred)} first_miss={first_miss} margin_nats={margin}")
                total += len(pred)
                agree += ok
            print(f"top-1 agreement {agree}/{total} = {agree / max(1, total):.4f}")


if __name__ == "__main__":
    main()
