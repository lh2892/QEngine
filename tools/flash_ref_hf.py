#!/usr/bin/env python3
"""BF16 reference of a qwen4-architecture model (Qwen3.8-Flash-Next, Qwen4-35B-A3B) from HF transformers, to check the
engine layer by layer: the residual after every decoder layer (all 4 hyper-connection streams, the layout of flash_run's
FLASH_DUMP) and the logits of the last prompt position.

  python3 tools/flash_ref_hf.py --model models/Qwen4-35B-A3B --ids 9707,11,1879 --out refs/q4
  FLASH_DUMP=out/dump.f32 build/flash_run35 --model models/Qwen4-35B-A3B-QE-INT4 --ids 9707,11,1879 --gen 1 --logits out/lg.f32
  python3 tools/flash_ref_hf.py --compare refs/q4 --dump out/dump.f32 --logits out/lg.f32

Writes OUT/resid.f32 ([layers][tokens][4 x hidden] fp32), OUT/logits.f32 ([vocab] fp32, last position) and
OUT/meta.json. The prompt is cut to the first 17 tokens (FLASH_DUMP holds the first prefill chunk of up to MAXP = 17
rows). Needs transformers with the model's architecture (qwen4_moe: 5.26.0). The decoder layers are loaded one at a
time (a few GB of RAM). MTP is not part of the HF model.

--quant QEDIR: the same forward with the engine's weight values, in fp32, to separate the engine's own error from the
quantization error: routed experts, shared expert and PLE key / value from the converted checkpoint QEDIR (INT4 g128),
INT8 g128 (bf16 scales, round half even: quantize_w8) where the engine quantizes at load (DeltaNet in / out when
stored BF16, attention q / k / v / o, router + shared gate, lm_head), the hyper-connection reads as the engine builds
them (down + inject with the norm weight folded in, INT8 g128; up INT8 g64 fp16 scales) and the INT8 n-gram table.
Not modelled: activation precision (fp16 / INT8 activations, FP8 KV cache) and the summation order.
"""
import argparse, json, os, sys, time

import numpy as np


class _Ckpt:
    """tensor name -> tensor read from the checkpoint's safetensors files (read on demand, nothing kept)"""
    def __init__(self, d):
        from safetensors import safe_open
        self.d = d
        idx = os.path.join(d, "model.safetensors.index.json")
        self.where = json.load(open(idx))["weight_map"]
        self.h = {}
        self.safe_open = safe_open

    def get(self, k):
        f = self.where[k]
        if f not in self.h:
            self.h[f] = self.safe_open(os.path.join(self.d, f), "pt")
        return self.h[f].get_tensor(k)

    def keys(self, pre):
        return [k for k in self.where if k.startswith(pre)]


def _load(mod, prefix, ck, skip=(), fp32=False):
    """materialize mod's parameters / buffers (meta) from the checkpoint names prefix + name (assign: no copies)"""
    sd = {}
    for n, _ in list(mod.named_parameters()) + list(mod.named_buffers()):
        k = prefix + n
        if any(s in n for s in skip):
            continue
        if k in ck.where:
            t = ck.get(k)
            sd[n] = t.float() if fp32 and t.is_floating_point() else t
    mod.load_state_dict(sd, strict=False, assign=True)


# ---------------------------------------------------------------- the engine's weight values (--quant)
def _deq4(packed, scale):
    """compressed-tensors INT4 g128: int32 [N, K/8] (nibble j of word c = k 8c + j, u = q + 8) + scale [N, K/128]"""
    import torch
    p = packed.to(torch.int64) & 0xFFFFFFFF
    u = (p.unsqueeze(-1) >> torch.arange(0, 32, 4)) & 0xF
    q = u.reshape(packed.shape[0], -1).float() - 8.0
    return q * scale.float().repeat_interleave(128, dim=-1)


def _fq8(w, g=128, sdt=None):
    """INT8 g`g` round trip as the engine computes it: scale = absmax / 127 rounded to sdt, q = rint(w / scale)"""
    import torch
    sdt = sdt or torch.bfloat16
    N, K = w.shape
    x = w.float().reshape(N, K // g, g)
    sc = (x.abs().amax(-1, keepdim=True) / 127.0).to(sdt).float()
    inv = torch.where(sc > 0, 1.0 / sc, torch.zeros_like(sc))
    q = torch.clamp(torch.round(x * inv), -127, 127)
    return (q * sc).reshape(N, K)


def _rtn(w, bits, sdt=None):
    """symmetric RTN at `bits`, group 128, scale = absmax / qmax x c with c from the converter's clip grid (min squared
    error per group), levels [-2^(b-1), 2^(b-1) - 1]: bits 4 = convert_flash_next.rtn_int4 (fp16 scales)"""
    import torch
    sdt = sdt or torch.float16
    N, K = w.shape
    g = w.float().reshape(N, K // 128, 128)
    qmax, qmin = 2 ** (bits - 1) - 1, -(2 ** (bits - 1))
    amax = g.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_e = best_s = None
    for c in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75):
        sc = (amax / qmax * c).to(sdt).float().clamp_min(1e-30)
        err = ((torch.clamp(torch.round(g / sc), qmin, qmax) * sc - g) ** 2).sum(-1, keepdim=True)
        if best_e is None:
            best_e, best_s = err, sc
        else:
            m = err < best_e
            best_e, best_s = torch.where(m, err, best_e), torch.where(m, sc, best_s)
    return (torch.clamp(torch.round(g / best_s), qmin, qmax) * best_s).reshape(N, K)


def _quant_hc(hc, inject):
    """hyper-connection read as the engine builds it (flash.cu hc_from, fused): D' = bf16(D (1 + w_norm)) INT8 g128,
    applied here as D' / (1 + w) after the norm's own (1 + w); up INT8 g64 with fp16 scales"""
    import torch
    w1 = 1.0 + hc.hc_norm.weight.float()
    for lin in [hc.input_mix_weight_down] + ([hc.block_inject_weight] if inject else []):
        d = (lin.weight.float() * w1).to(torch.bfloat16).float()
        # (1 + w) = 0: the norm zeroes that input channel, so its weight column never contributes (division guarded)
        lin.weight.data = torch.where(w1 != 0, _fq8(d) / torch.where(w1 != 0, w1, torch.ones_like(w1)), torch.zeros_like(d))
    hc.input_mix_weight_up.weight.data = _fq8(hc.input_mix_weight_up.weight.float(), 64, torch.float16)


def _quant_layer(m, i, qk, eb="ckpt", sb="ckpt"):
    """one decoder layer (fp32, loaded from the BF16 source) -> the engine's values. eb / sb: routed / shared experts
    "ckpt" (the converted checkpoint's INT4), "16" (BF16 kept), or a bit width (RTN g128 from BF16, _rtn)"""
    import torch
    pre = f"model.language_model.layers.{i}."
    ex = m.mlp.experts
    for nm in ("gate_up_proj", "down_proj"):
        w = getattr(ex, nm)
        if eb == "ckpt":
            pk, sc = qk.get(pre + f"mlp.experts.{nm}.weight_packed"), qk.get(pre + f"mlp.experts.{nm}.weight_scale")
            for e in range(w.shape[0]):
                w.data[e] = _deq4(pk[e], sc[e])
        elif eb != "16":
            for e in range(w.shape[0]):
                w.data[e] = _rtn(w.data[e], int(eb))
    sh = m.mlp.shared_expert
    if sb == "ckpt":
        gu = _deq4(qk.get(pre + "mlp.shared_expert.gate_up_proj.weight_packed"), qk.get(pre + "mlp.shared_expert.gate_up_proj.weight_scale"))
        n = sh.gate_proj.weight.shape[0]
        sh.gate_proj.weight.data, sh.up_proj.weight.data = gu[:n].clone(), gu[n:].clone()
        sh.down_proj.weight.data = _deq4(qk.get(pre + "mlp.shared_expert.down_proj.weight_packed"),
                                         qk.get(pre + "mlp.shared_expert.down_proj.weight_scale"))
    elif sb != "16":
        for lin in (sh.gate_proj, sh.up_proj, sh.down_proj):
            lin.weight.data = _rtn(lin.weight.data, int(sb))
    if getattr(m, "ple", None) is not None:
        for nm in ("key_proj", "value_proj"):
            getattr(m.ple, nm).weight.data = _deq4(qk.get(pre + f"ple.{nm}.weight_packed"), qk.get(pre + f"ple.{nm}.weight_scale"))
    if hasattr(m, "linear_attn"):
        la = m.linear_attn
        for nm in ("in_proj_qkv", "in_proj_z", "out_proj"):
            k = pre + f"linear_attn.{nm}.weight_packed"
            lin = getattr(la, nm)
            lin.weight.data = _deq4(qk.get(k), qk.get(pre + f"linear_attn.{nm}.weight_scale")) if k in qk.where else _fq8(lin.weight)
    else:
        sa = m.self_attn
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(sa, nm)
            lin.weight.data = _fq8(lin.weight)
    # router + shared-expert gate: one INT8 matrix (router8)
    m.mlp.gate.weight.data = _fq8(m.mlp.gate.weight)
    m.mlp.shared_expert_gate.weight.data = _fq8(m.mlp.shared_expert_gate.weight)
    _quant_hc(m.attn_hyper_connection, True)
    _quant_hc(m.mlp_hyper_connection, True)


class _ShardEmbeddingQ8:
    """the INT8 n-gram table (ngram_int8.safetensors: U8 rows of dim int8 + fp16 scale), decoded as the engine does
    (bf16(q * scale))"""
    def __init__(self, ck, prefix):
        import torch
        self.ck, self.prefix, self.torch = ck, prefix, torch
        t0 = ck.get(prefix + "shard_0")
        self.rows, self.dim = t0.shape[0], t0.shape[1] - 2
        self.cache = {}
        self.weight = torch.empty(0)

    def __call__(self, ids):
        torch = self.torch
        flat = ids.reshape(-1).tolist()
        out = torch.empty(len(flat), self.dim)
        for j, r in enumerate(flat):
            s, i = divmod(int(r), self.rows)
            if s not in self.cache:
                self.cache[s] = self.ck.get(f"{self.prefix}shard_{s}")
            row = self.cache[s][i]
            q = row[:self.dim].view(torch.int8).float()
            sc = row[self.dim:].clone().view(torch.float16).float()
            out[j] = (q * sc).to(torch.bfloat16).float()
        return out.reshape(*ids.shape, self.dim)


class _ShardEmbedding:
    """stands in for the PLE n-gram nn.Embedding (20B rows of BF16 on Qwen4-35B): reads only the rows asked for from
    the checkpoint's shards (ngram_embedding.shard_<i>.weight, [rows][dim] each)"""
    def __init__(self, ck, prefix):
        import torch
        self.ck, self.prefix, self.torch = ck, prefix, torch
        t0 = ck.get(prefix + "shard_0.weight")
        self.rows, self.dim = t0.shape
        self.cache = {}
        self.weight = torch.empty(0, dtype=torch.bfloat16)  # the HF forward reads ngram_embedding.weight.device

    def __call__(self, ids):
        torch = self.torch
        flat = ids.reshape(-1).tolist()
        out = torch.empty(len(flat), self.dim, dtype=torch.bfloat16)
        for j, r in enumerate(flat):
            s, i = divmod(int(r), self.rows)
            if s not in self.cache:
                self.cache[s] = self.ck.get(f"{self.prefix}shard_{s}.weight")  # one shard (~0.3 GB), kept while used
            out[j] = self.cache[s][i]
        return out.reshape(*ids.shape, self.dim)


def run_ref(a):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText
    torch.set_num_threads(a.threads)
    ids = [int(x) for x in a.ids.split(",") if x]
    if not (a.all_logits or a.kl_ref):
        ids = ids[:17]  # (FLASH_DUMP holds the first prefill chunk)
    keep_resid = len(ids) <= 17
    cfg = AutoConfig.from_pretrained(a.model)
    t = cfg.text_config
    t0 = time.time()
    ck = _Ckpt(a.model)
    qk = _Ckpt(a.quant) if a.quant else None
    fp32 = qk is not None
    dt = torch.float32 if fp32 else torch.bfloat16
    # the model on the meta device: the trunk outside the decoder layers is loaded now, each decoder layer just before it
    # runs (and dropped after), the n-gram embedding row by row: ~one layer of RAM instead of the whole BF16 model
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(cfg, dtype=dt)
    model.eval()
    lm = model.model.language_model
    layers = lm.layers
    for n, m in lm.named_children():
        if n != "layers":
            _load(m, f"model.language_model.{n}.", ck, fp32=fp32)
    _load(model.lm_head, "lm_head.", ck, fp32=fp32)
    if fp32:
        _quant_hc(lm.hyper_connection_mixer, False)
        model.lm_head.weight.data = _fq8(model.lm_head.weight)
    # computed buffers (rotary inv_freq, ...) are not in the checkpoint: rebuild those modules on the CPU
    with torch.device("cpu"):
        lm.rotary_emb = type(lm.rotary_emb)(config=t)
    ngram_pre = None
    for i, layer in enumerate(layers):
        if getattr(layer, "ple", None) is not None:
            ngram_pre = f"model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding."
            emb = layer.ple.ple_embedding
            del emb._modules["ngram_embedding"]  # a plain attribute: not an nn.Module, not moved by .to()
            if fp32:
                object.__setattr__(emb, "ngram_embedding", _ShardEmbeddingQ8(qk, f"model.language_model.layers.{i}.ple.ple_embedding.ngram_q8."))
            else:
                object.__setattr__(emb, "ngram_embedding", _ShardEmbedding(ck, ngram_pre))
    res = [None] * len(layers)
    route = [None] * len(layers)  # top-k experts per row of the prompt forward ([rows][k], descending)

    def rhook(i):
        def f(_m, _inp, out):
            if route[i] is None:
                route[i] = out[2].cpu().numpy().astype(np.int32)
        return f

    def pre(i):
        def f(m, _inp):
            _load(m, f"model.language_model.layers.{i}.", ck, skip=("ngram_embedding",), fp32=fp32)
            if fp32:
                _quant_layer(m, i, qk, a.experts, a.shared)
            left = [n for n, p in list(m.named_parameters()) + list(m.named_buffers()) if p.device.type == "meta"]
            assert not left, f"layer {i}: not in the checkpoint: {left[:6]}"
        return f

    def hook(i):
        def f(m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if res[i] is None and keep_resid:  # the prompt forward (greedy steps after it: not recorded)
                res[i] = h[0].float().cpu().numpy()  # [tokens][4 x hidden]
            m.to("meta")
        return f

    left = [n for n, p in list(lm.named_parameters()) + list(lm.named_buffers())
            if p.device.type == "meta" and not n.startswith("layers.")]
    assert not left, f"trunk tensors not in the checkpoint: {left[:6]}"
    print(f"set up in {time.time() - t0:.0f} s", flush=True)
    hs = [layers[i].register_forward_pre_hook(pre(i)) for i in range(len(layers))]
    hs += [layers[i].mlp.gate.register_forward_hook(rhook(i)) for i in range(len(layers))]
    hs += [layers[i].register_forward_hook(hook(i)) for i in range(len(layers))]
    t0 = time.time()
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), use_cache=False)
        print(f"forward of {len(ids)} tokens in {time.time() - t0:.0f} s", flush=True)
        # greedy continuation (no cache: every step reruns the whole sequence, streaming the layers again)
        gen, seq = [], list(ids) + [int(out.logits[0, -1].argmax())]
        gen.append(seq[-1])
        for _ in range(a.gen - 1):
            o2 = model(input_ids=torch.tensor([seq]), use_cache=False)
            seq.append(int(o2.logits[0, -1].argmax()))
            gen.append(seq[-1])
            print(f"  generated {len(gen)}/{a.gen}", flush=True)
    for h in hs:
        h.remove()
    os.makedirs(a.out, exist_ok=True)
    if keep_resid:
        r = np.stack(res).astype(np.float32)
        assert r.shape == (t.num_hidden_layers, len(ids), 4 * t.hidden_size), r.shape
        r.tofile(os.path.join(a.out, "resid.f32"))
    if a.all_logits:  # every position, for --kl-ref of other runs
        out.logits[0].float().cpu().numpy().astype(np.float32).tofile(os.path.join(a.out, "logits_all.f32"))
    if a.kl_ref:  # per-position KL(ref || this) and top-1 agreement against a run written with --all-logits
        lr = np.memmap(os.path.join(a.kl_ref, "logits_all.f32"), np.float32, "r").reshape(len(ids), -1)
        le = out.logits[0].float()
        kls, agree = [], []
        for p in range(len(ids)):
            lp = torch.log_softmax(torch.from_numpy(np.asarray(lr[p])).double(), -1)
            lq = torch.log_softmax(le[p].double(), -1)
            kls.append(float((lp.exp() * (lp - lq)).sum()))
            agree.append(int(lp.argmax()) == int(lq.argmax()))
        kls = np.array(kls)
        res_kl = {"positions": len(ids), "mean_kl": float(kls.mean()), "median_kl": float(np.median(kls)),
                  "p90_kl": float(np.percentile(kls, 90)), "max_kl": float(kls.max()), "top1": float(np.mean(agree)),
                  "experts": a.experts, "shared": a.shared, "quant": bool(a.quant)}
        json.dump({**res_kl, "per_position": kls.tolist()}, open(os.path.join(a.out, "kl.json"), "w"))
        print("KL", json.dumps(res_kl))
    np.stack(route).tofile(os.path.join(a.out, "route.i32"))  # [layers][rows][k] int32 (flash_run FLASH_RDUMP order)
    lg = out.logits[0, -1].float().cpu().numpy().astype(np.float32)
    lg.tofile(os.path.join(a.out, "logits.f32"))
    json.dump({"model": os.path.abspath(a.model), "ids": ids, "layers": t.num_hidden_layers, "hidden": t.hidden_size,
               "vocab": int(lg.shape[0]), "top5": np.argsort(-lg)[:5].tolist(), "greedy": gen},
              open(os.path.join(a.out, "meta.json"), "w"))
    print("top5", np.argsort(-lg)[:5].tolist())
    print("greedy", ",".join(map(str, gen)))


def compare(a):
    m = json.load(open(os.path.join(a.compare, "meta.json")))
    L, T, RW = m["layers"], len(m["ids"]), 4 * m["hidden"]
    ref = np.fromfile(os.path.join(a.compare, "resid.f32"), np.float32).reshape(L, T, RW)
    if a.dump:
        d = np.fromfile(a.dump, np.float32)
        assert d.size == L * T * RW, f"dump has {d.size} floats, expected {L} x {T} x {RW}"
        d = d.reshape(L, T, RW)
        print("layer  rel.err (all rows)  worst row  cos(min)")
        for li in range(L):
            e = np.linalg.norm(d[li] - ref[li], axis=1) / np.maximum(np.linalg.norm(ref[li], axis=1), 1e-12)
            cos = (d[li] * ref[li]).sum(1) / np.maximum(np.linalg.norm(d[li], axis=1) * np.linalg.norm(ref[li], axis=1), 1e-12)
            tot = np.linalg.norm(d[li] - ref[li]) / max(np.linalg.norm(ref[li]), 1e-12)
            print(f"{li:5d}  {tot:16.4f}  {e.max():9.4f}  {cos.min():8.5f}")
    if a.logits:
        # flash_run --logits holds card 0's vocabulary slice (ids 0 .. n-1): KL over that slice, both renormalized
        le = np.fromfile(a.logits, np.float32)
        lr = np.fromfile(os.path.join(a.compare, "logits.f32"), np.float32)[:le.size]
        def lsm(x):
            x = x.astype(np.float64) - x.max()
            return x - np.log(np.exp(x).sum())
        p, q = lsm(lr), lsm(le)
        kl = float((np.exp(p) * (p - q)).sum())
        print(f"logits (ids 0..{le.size - 1}): KL(ref || engine) {kl:.4g}, top5 ref {np.argsort(-lr)[:5].tolist()} "
              f"engine {np.argsort(-le)[:5].tolist()}")
    if a.gen_ids:
        g = [int(x) for x in a.gen_ids.split(",") if x]
        r = m.get("greedy", [])
        n = next((i for i, (x, y) in enumerate(zip(g, r)) if x != y), min(len(g), len(r)))
        print(f"greedy: {n} of {min(len(g), len(r))} tokens match the reference" + (f" (first difference at {n})" if n < min(len(g), len(r)) else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--ids", default="")
    ap.add_argument("--out", default="refs/flash")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--quant", default="", help="converted QEngine checkpoint: the reference with the engine's weight values (fp32)")
    ap.add_argument("--experts", default="ckpt", help="--quant: routed experts ckpt (the checkpoint's INT4) / 16 (BF16) / 4 / 6 / 8 (RTN g128)")
    ap.add_argument("--shared", default="ckpt", help="--quant: shared expert ckpt / 16 / 4 / 6 / 8")
    ap.add_argument("--all-logits", action="store_true", help="write logits_all.f32 (every position; the whole prompt is used)")
    ap.add_argument("--kl-ref", default="", help="a run written with --all-logits: per-position KL and top-1 against it (kl.json)")
    ap.add_argument("--gen", type=int, default=1, help="greedy tokens of the reference (each a full forward)")
    ap.add_argument("--gen-ids", default="", help="compare: the engine's generated ids (comma list)")
    ap.add_argument("--compare", default="", help="a reference dir written by this tool")
    ap.add_argument("--dump", default="", help="flash_run FLASH_DUMP file")
    ap.add_argument("--logits", default="", help="flash_run --logits file (last prompt position)")
    a = ap.parse_args()
    if a.compare:
        compare(a)
    else:
        if not a.model or not a.ids:
            sys.exit("--model and --ids are needed for a reference run")
        run_ref(a)
