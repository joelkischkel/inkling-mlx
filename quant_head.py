"""Quantize MiniCPM5's BF16 lm_head and embed_tokens to affine 4-bit (group 64); every other tensor is unchanged.
Lossless with respect to a full re-conversion: those two tensors are already BF16 originals in the source repo.
Usage: python quant_head.py SRC_DIR DST_DIR [BITS] [GROUP]"""
import json, os, shutil, sys

import mlx.core as mx

src, dst = sys.argv[1], sys.argv[2]
bits = int(sys.argv[3]) if len(sys.argv) > 3 else 4
group = int(sys.argv[4]) if len(sys.argv) > 4 else 64
TARGETS = {"lm_head", "model.embed_tokens"}

os.makedirs(dst, exist_ok=True)
index = json.load(open(f"{src}/model.safetensors.index.json"))
wmap = index["weight_map"]
touched = {wmap[f"{t}.weight"] for t in TARGETS}

for f in os.listdir(src):
    if f.startswith(".") or os.path.isdir(f"{src}/{f}") or f in touched or f in ("config.json", "model.safetensors.index.json"):
        continue
    if not os.path.exists(f"{dst}/{f}"):
        os.link(f"{src}/{f}", f"{dst}/{f}")  # hard link: unchanged shards cost no disk

for shard in sorted(touched):
    w = mx.load(f"{src}/{shard}")
    for t in TARGETS:
        k = f"{t}.weight"
        if k not in w:
            continue
        assert w[k].dtype == mx.bfloat16, (k, w[k].dtype)
        q, s, b = mx.quantize(w[k], group_size=group, bits=bits)
        print(f"{k}: {tuple(w[k].shape)} bf16 {w[k].nbytes / 1e9:.3f} GB -> {(q.nbytes + s.nbytes + b.nbytes) / 1e9:.3f} GB")
        w[k], w[f"{t}.scales"], w[f"{t}.biases"] = q, s, b
        wmap[f"{t}.scales"] = wmap[f"{t}.biases"] = shard
    mx.save_safetensors(f"{dst}/{shard}", w, metadata={"format": "mlx"})

json.dump(index, open(f"{dst}/model.safetensors.index.json", "w"), indent=2)
cfg = json.load(open(f"{src}/config.json"))
for key in ("quantization", "quantization_config"):
    for t in TARGETS:
        if key in cfg:
            cfg[key][t] = {"group_size": group, "bits": bits}
json.dump(cfg, open(f"{dst}/config.json", "w"), indent=2)
print("done ->", dst)
