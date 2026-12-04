#!/usr/bin/env python3
"""BF16 reference of a qwen4-architecture model (Qwen3.8-Flash-Next, Qwen4-35B-A3B) from HF transformers, to check the
engine layer by layer: the residual after every decoder layer (all 4 hyper-connection streams, the layout of flash_run's
FLASH_DUMP) and the logits of the last prompt position.

  python3 tools/flash_ref_hf.py --model models/Qwen4-35B-A3B --ids 9707,11,1879 --out refs/q4
  FLASH_DUMP=out/dump.f32 build/flash_run35 --model models/Qwen4-35B-A3B-QE-INT4 --ids 9707,11,1879 --gen 1 --logits out/lg.f32
  python3 tools/flash_ref_hf.py --compare refs/q4 --dump out/dump.f32 --logits out/lg.f32

Writes OUT/resid.f32 ([layers][tokens][4 x hidden] fp32), OUT/logits.f32 ([vocab] fp32, last position) and
OUT/meta.json. The prompt is cut to the first 17 tokens (FLASH_DUMP holds the first prefill chunk of up to MAXP = 17
rows). Needs transformers with the model's architecture (qwen4_moe: 5.26.0) and RAM for the BF16 weights, or a
memory-limited run (the weights are memory-mapped; see --threads). MTP is not part of the HF model.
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


def _load(mod, prefix, ck, skip=()):
    """materialize mod's parameters / buffers (meta) from the checkpoint names prefix + name (assign: no copies)"""
    sd = {}
    for n, _ in list(mod.named_parameters()) + list(mod.named_buffers()):
        k = prefix + n
        if any(s in n for s in skip):
            continue
        if k in ck.where:
            sd[n] = ck.get(k)
    mod.load_state_dict(sd, strict=False, assign=True)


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
    ids = [int(x) for x in a.ids.split(",") if x][:17]
    cfg = AutoConfig.from_pretrained(a.model)
    t = cfg.text_config
    t0 = time.time()
    ck = _Ckpt(a.model)
    # the model on the meta device: the trunk outside the decoder layers is loaded now, each decoder layer just before it
    # runs (and dropped after), the n-gram embedding row by row: ~one layer of RAM instead of the whole BF16 model
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)
    model.eval()
    lm = model.model.language_model
    layers = lm.layers
    for n, m in lm.named_children():
        if n != "layers":
            _load(m, f"model.language_model.{n}.", ck)
    _load(model.lm_head, "lm_head.", ck)
    # computed buffers (rotary inv_freq, ...) are not in the checkpoint: rebuild those modules on the CPU
    with torch.device("cpu"):
        lm.rotary_emb = type(lm.rotary_emb)(config=t)
    ngram_pre = None
    for i, layer in enumerate(layers):
        if getattr(layer, "ple", None) is not None:
            ngram_pre = f"model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding."
            emb = layer.ple.ple_embedding
            del emb._modules["ngram_embedding"]  # a plain attribute: not an nn.Module, not moved by .to()
            object.__setattr__(emb, "ngram_embedding", _ShardEmbedding(ck, ngram_pre))
    res = [None] * len(layers)

    def pre(i):
        def f(m, _inp):
            _load(m, f"model.language_model.layers.{i}.", ck, skip=("ngram_embedding",))
            left = [n for n, p in list(m.named_parameters()) + list(m.named_buffers()) if p.device.type == "meta"]
            assert not left, f"layer {i}: not in the checkpoint: {left[:6]}"
        return f

    def hook(i):
        def f(m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if res[i] is None:  # the prompt forward (greedy steps after it: not recorded)
                res[i] = h[0].float().cpu().numpy()  # [tokens][4 x hidden]
            m.to("meta")
        return f

    left = [n for n, p in list(lm.named_parameters()) + list(lm.named_buffers())
            if p.device.type == "meta" and not n.startswith("layers.")]
    assert not left, f"trunk tensors not in the checkpoint: {left[:6]}"
    print(f"set up in {time.time() - t0:.0f} s", flush=True)
    hs = [layers[i].register_forward_pre_hook(pre(i)) for i in range(len(layers))]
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
    r = np.stack(res).astype(np.float32)
    assert r.shape == (t.num_hidden_layers, len(ids), 4 * t.hidden_size), r.shape
    r.tofile(os.path.join(a.out, "resid.f32"))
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
