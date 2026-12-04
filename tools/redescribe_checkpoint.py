"""Rewrite only the quantization description of an existing convert_flash_next.py checkpoint (config.json
qengine_quant / qengine_quant_calibrated / quantization_config), with the converter's current qengine_config().

Nothing else changes: weights, tokenizer, chat template, qengine_expert_bits, qengine_checkpoint and every other
config.json key stay as they are (convert_flash_next.py --config-only also re-copies the source's tokenizer and
template files). The conversion's settings are read from the checkpoint itself: expert width from
qengine_expert_bits (absent: 4), shared expert BF16 when its .weight tensors are in the index, --keep-bf16 from
qengine_quant_calibrated.bf16_int8_at_load, the source from --src (its config.json says whether it was AutoRound).
The old config.json is kept as config.json.bak-desc.

usage: python3 tools/redescribe_checkpoint.py --src BF16_OR_AUTOROUND_SOURCE DST [DST ...] [--dry-run]"""
import argparse, json, os, shutil, sys, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="the conversion's source checkpoint (its config.json)")
    ap.add_argument("dst", nargs="+")
    ap.add_argument("--dry-run", action="store_true", help="print the new description, write nothing")
    a = ap.parse_args()
    os.environ["QE_CONV_SRC_CONFIG"] = os.path.abspath(os.path.join(a.src, "config.json"))
    import convert_flash_next as cf  # sizes (NE, H) from QE_CONV_SRC_CONFIG
    cf.NE, cf.H, cf.I, cf.NL, cf.NG_ROWS = cf._shape()
    for d in a.dst:
        cfg_path = os.path.join(d, "config.json")
        old = json.load(open(cfg_path))
        wmap = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        shared16 = any(k.startswith("model.language_model.layers.") and ".mlp.shared_expert." in k and k.endswith("_proj.weight")
                       for k in wmap)
        calib = old.get("qengine_quant_calibrated") or {}
        keep = calib.get("bf16_int8_at_load") or ""
        conv = types.SimpleNamespace(dst=d, checkpoint_id="", dense_gptq=calib.get("dense_gptq") and "?" or "",
                                     experts_gptq="", keep_bf16=keep, expert_bits=old.get("qengine_expert_bits") or 4,
                                     shared_bf16=shared16)
        keep16 = tuple(c for c in keep.split(",") if c)
        new = cf.qengine_config(json.load(open(os.path.join(a.src, "config.json"))), conv, keep16, ())
        out = dict(old)
        for k in ("qengine_quant", "qengine_quant_calibrated", "quantization_config"):
            out[k] = new[k]
        print(f"== {d}: {conv.expert_bits}-bit experts, shared {'BF16 (INT8 at load)' if shared16 else 'groups'}")
        print("   experts:", out["qengine_quant"]["experts"])
        print("   shared :", out["qengine_quant"]["shared_expert"])
        print("   groups :", ", ".join(out["quantization_config"]["config_groups"]))
        print("   ngram  :", out["qengine_quant"]["ngram_table"])
        if a.dry_run:
            continue
        shutil.copy2(cfg_path, cfg_path + ".bak-desc")
        json.dump(out, open(cfg_path + ".tmp", "w"), indent=1)
        os.replace(cfg_path + ".tmp", cfg_path)


if __name__ == "__main__":
    main()
