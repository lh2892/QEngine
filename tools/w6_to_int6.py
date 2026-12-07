#!/usr/bin/env python3
"""Rewrite a QE-W6 checkpoint (tools/convert_flash_next.py --expert-bits 6 before this change) into the INT6 layout that
QEngine 1.7.3+ loads natively (checkpoint format "int6", the A-INT6 checkpoints): the only difference is `weight_hi`.

  QE-W6:  weight_hi I32 [..., K/8]: one nibble per value, in weight_packed's order (value c = column 8w + j at bits 4j of
          word w), holding u >> 4 (0..3) for u = q + 32
  INT6:   weight_hi I32 [..., K/16]: 2-bit fields, 16 per int32 in column order (column c at bits 2 (c % 16) of word c / 16)

weight_packed (the low nibbles), weight_scale (fp16 [.., K/128]), the row order (gate rows, then up rows) and every other
tensor stay as they are, routed and shared experts alike. Files without weight_hi are hard-linked (symlinks are copied as
links); config.json gets `qengine_expert_layout: "int6"`. Every converted tensor is checked by unpacking both layouts.

  python3 tools/w6_to_int6.py models/Qwen4-35B-A3B-QE-W6 models/Qwen4-35B-A3B-QE-W6-I6
"""
import argparse
import json
import os
import shutil
import struct
import sys

import numpy as np


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def hi_to_int6(x):
    """int32 [..., K/8] nibble-per-value high bits -> int32 [..., K/16] 2-bit fields"""
    u = x.view(np.uint32)
    nib = (u[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 15  # [..., K/8, 8]: column 8w + j
    if nib.max() > 3:
        raise SystemExit("weight_hi holds values above 3: not a 6-bit (u = q + 32) high-bit plane")
    v = nib.reshape(*u.shape[:-1], u.shape[-1] // 2, 16)  # [..., K/16, 16]: column 16 w + i
    out = np.zeros(v.shape[:-1], np.uint32)
    for i in range(16):
        out |= v[..., i] << np.uint32(2 * i)
    # check: unpack the result and compare with the nibbles
    back = (out[..., None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    if not np.array_equal(back.reshape(nib.shape), nib):
        raise SystemExit("internal error: the repacked high bits do not unpack to the source")
    return out.view(np.int32)


def convert_file(src, dst):
    hdr, base = read_header(src)
    meta = hdr.pop("__metadata__", None)
    his = [k for k in hdr if k.endswith(".weight_hi")]
    if not his:
        return 0
    names = sorted(hdr, key=lambda k: hdr[k]["data_offsets"][0])
    data = np.memmap(src, np.uint8, "r")
    out_hdr, blobs, off = {}, [], 0
    for k in names:
        v = hdr[k]
        a, b = v["data_offsets"]
        raw = data[base + a: base + b]
        if k.endswith(".weight_hi"):
            if v["dtype"] != "I32":
                raise SystemExit(f"{src}: {k} is {v['dtype']}, expected I32")
            x = np.frombuffer(raw, np.int32).reshape(v["shape"])
            if x.shape[-1] % 2:
                raise SystemExit(f"{src}: {k} {list(x.shape)}: odd last dimension")
            pk = k[: -len("weight_hi")] + "weight_packed"
            if pk not in hdr or hdr[pk]["shape"] != v["shape"]:
                raise SystemExit(f"{src}: {k} {v['shape']} does not match {pk} {hdr.get(pk, {}).get('shape')}: already INT6?")
            # in slices of the leading dimension (experts or rows): the unpacked check copies are 8x the tensor
            step = max(1, (16 << 20) // max(1, x[0].nbytes)) if x.ndim > 1 else len(x)
            y = np.concatenate([hi_to_int6(x[i:i + step]) for i in range(0, len(x), step)])
            blob = y.tobytes()
            out_hdr[k] = {"dtype": "I32", "shape": list(y.shape), "data_offsets": [off, off + len(blob)]}
        else:
            blob = raw
            out_hdr[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + len(blob)]}
        blobs.append(blob)
        off += len(blob)
    if meta is not None:
        out_hdr = {"__metadata__": meta, **out_hdr}
    h = json.dumps(out_hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    tmp = dst + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for blob in blobs:
            f.write(blob if isinstance(blob, bytes) else blob.tobytes())
    os.replace(tmp, dst)
    return len(his)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    a = ap.parse_args()
    if os.path.exists(a.dst):
        sys.exit(f"{a.dst} exists")
    tmpd = a.dst.rstrip("/") + ".partial"
    os.makedirs(tmpd, exist_ok=True)
    total = 0
    for name in sorted(os.listdir(a.src)):
        s, d = os.path.join(a.src, name), os.path.join(tmpd, name)
        if os.path.lexists(d):
            continue
        if os.path.islink(s):
            os.symlink(os.readlink(s), d)
        elif os.path.isdir(s):
            shutil.copytree(s, d, symlinks=True, copy_function=os.link)
        elif name == "config.json":
            c = json.load(open(s))
            c["qengine_expert_layout"] = "int6"
            c.pop("qengine_expert_bits", None)
            json.dump(c, open(d, "w"), indent=2)
        elif name.endswith(".safetensors") and any(k.endswith(".weight_hi") for k in read_header(s)[0]):
            n = convert_file(s, d)
            total += n
            print(f"{name}: {n} weight_hi tensors repacked", flush=True)
        else:
            os.link(s, d)
    if not total:
        sys.exit("no weight_hi tensors found: not a QE-W6 checkpoint")
    idx = os.path.join(tmpd, "model.safetensors.index.json")
    if os.path.exists(idx):  # the index only maps names to files: unchanged, but a hard link would share edits
        os.unlink(idx)
        shutil.copyfile(os.path.join(a.src, "model.safetensors.index.json"), idx)
    os.rename(tmpd, a.dst)
    print(f"{a.dst}: {total} weight_hi tensors in the INT6 layout")


if __name__ == "__main__":
    main()
