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


def run_ref(a):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText
    torch.set_num_threads(a.threads)
    ids = [int(x) for x in a.ids.split(",") if x][:17]
    cfg = AutoConfig.from_pretrained(a.model)
    t = cfg.text_config
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cpu")
    model.eval()
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    lm = model.model.language_model
    layers = lm.layers
    res = [None] * len(layers)

    def hook(i):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            res[i] = h[0].float().cpu().numpy()  # [tokens][4 x hidden]
        return f

    hs = [layers[i].register_forward_hook(hook(i)) for i in range(len(layers))]
    t0 = time.time()
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), use_cache=False)
    for h in hs:
        h.remove()
    print(f"forward of {len(ids)} tokens in {time.time() - t0:.0f} s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    r = np.stack(res).astype(np.float32)
    assert r.shape == (t.num_hidden_layers, len(ids), 4 * t.hidden_size), r.shape
    r.tofile(os.path.join(a.out, "resid.f32"))
    lg = out.logits[0, -1].float().cpu().numpy().astype(np.float32)
    lg.tofile(os.path.join(a.out, "logits.f32"))
    json.dump({"model": os.path.abspath(a.model), "ids": ids, "layers": t.num_hidden_layers, "hidden": t.hidden_size,
               "vocab": int(lg.shape[0]), "top5": np.argsort(-lg)[:5].tolist()}, open(os.path.join(a.out, "meta.json"), "w"))
    print("top5", np.argsort(-lg)[:5].tolist())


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
        lr = np.fromfile(os.path.join(a.compare, "logits.f32"), np.float32)
        le = np.fromfile(a.logits, np.float32)[:lr.size]
        def lsm(x):
            x = x.astype(np.float64) - x.max()
            return x - np.log(np.exp(x).sum())
        p, q = lsm(lr), lsm(le)
        kl = float((np.exp(p) * (p - q)).sum())
        print(f"logits: KL(ref || engine) {kl:.4g}, top5 ref {np.argsort(-lr)[:5].tolist()} engine {np.argsort(-le)[:5].tolist()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--ids", default="")
    ap.add_argument("--out", default="refs/flash")
    ap.add_argument("--threads", type=int, default=8)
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
