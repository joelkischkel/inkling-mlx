"""Requantize the 128E MLX 3-bit model's experts to fewer bits, so the whole model fits in RAM (no streaming).

  ~/InklingData/venv-mlx/bin/python app/requant.py SRC_3BIT_DIR OUT_DIR [BITS] [GROUP] [--mse]

Non-expert weights come unchanged from SRC's offload sibling (resident-0001.safetensors) via an APFS clone (no space),
or from SRC itself when there is no offload sibling (`inkling setup` in-RAM path).
Experts: dequantize 3-bit -> requantize at BITS (default 2, group 64), one projection at a time (~0.7 GB peak).
--mse: per-group least-squares fit (fit_mse) instead of mx.quantize min/max. --check: self-test.
--resident MODEL_DIR [BITS]: in place, text attention + lm_head from 8-bit to BITS (default 4), fit_mse.
"""
import json, os, shutil, subprocess, sys

import mlx.core as mx


from quant_fit import fit_mse  # noqa: E402  (importable without running this script)


def _check():  # fit_mse must round-trip through mx.dequantize and beat mx.quantize's error
    w = mx.random.normal((256, 512)).astype(mx.bfloat16)
    pq, ps, pb = fit_mse(w, 64, 2, mx.bfloat16)
    mine = ((mx.dequantize(pq, ps, pb, group_size=64, bits=2) - w) ** 2).mean().item()
    ref = ((mx.dequantize(*mx.quantize(w, group_size=64, bits=2), group_size=64, bits=2) - w) ** 2).mean().item()
    assert mine < ref * 0.9, (mine, ref)
    print(f"check ok: mse {mine:.4f} vs mx.quantize {ref:.4f}")


def requant_resident(model_dir, bits, rows=8192):
    """In place: text attention projections + lm_head (8-bit) -> `bits`, fit_mse per row chunk (lm_head is 201k rows)."""
    path = os.path.join(model_dir, "resident-0001.safetensors")
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    w = mx.load(path)
    mods = [k for k, v in cfg["quantization"].items() if isinstance(v, dict) and v["bits"] == 8
            and (k == "language_model.lm_head" or (k.startswith("language_model.model.layers.") and ".self_attn." in k))]
    for m in mods:
        q = cfg["quantization"][m]
        full = mx.dequantize(w[f"{m}.weight"], w[f"{m}.scales"], w[f"{m}.biases"], group_size=q["group_size"], bits=8)
        dtype = w[f"{m}.scales"].dtype
        parts = [fit_mse(full[i:i + rows], q["group_size"], bits, dtype) for i in range(0, full.shape[0], rows)]
        for i, kind in enumerate(("weight", "scales", "biases")):
            w[f"{m}.{kind}"] = mx.concatenate([p[i] for p in parts])
        mx.eval([w[f"{m}.{k}"] for k in ("weight", "scales", "biases")])
        for c in (cfg["quantization"], cfg.get("quantization_config", {})):
            c[m] = {"group_size": q["group_size"], "bits": bits, "mode": "affine"}
    tmp = path + ".tmp.safetensors"
    mx.save_safetensors(tmp, w)
    os.replace(tmp, path)
    json.dump(cfg, open(os.path.join(model_dir, "config.json"), "w"), indent=1)
    print(f"{len(mods)} modules -> {bits}-bit; resident {os.path.getsize(path) / 1e9:.2f} GB")


if sys.argv[1] == "--check":
    _check(); raise SystemExit
if sys.argv[1] == "--resident":  # requant.py --resident MODEL_DIR [BITS]
    requant_resident(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4); raise SystemExit
MSE = "--mse" in sys.argv
sys.argv = [a for a in sys.argv if a != "--mse"]
src, out = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
bits = int(sys.argv[3]) if len(sys.argv) > 3 else 2
group = int(sys.argv[4]) if len(sys.argv) > 4 else 64
resident_dir = src + "-offload"
os.makedirs(out, exist_ok=True)

# small files + mtp + resident weights: clone (APFS copy-on-write, takes no space)
for name in os.listdir(src):
    if name.endswith(".safetensors") and name.startswith("model-") or name in ("model.safetensors.index.json", "config.json"):
        continue
    subprocess.run(["cp", "-cR", os.path.join(src, name), out], check=True)
src_map = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
if os.path.exists(os.path.join(resident_dir, "resident-0001.safetensors")):
    subprocess.run(["cp", "-c", os.path.join(resident_dir, "resident-0001.safetensors"), out], check=True)
    weight_map = dict(json.load(open(os.path.join(resident_dir, "model.safetensors.index.json")))["weight_map"])
else:  # no streamed setup: the resident file is exactly the download's non-expert tensors (checked against moe_offload)
    res = {}
    for f in sorted(set(src_map.values())):
        res.update({k: v for k, v in mx.load(os.path.join(src, f)).items() if ".switch_mlp." not in k})
    mx.save_safetensors(os.path.join(out, "resident-0001.safetensors"), res, metadata={"format": "mlx"})
    weight_map = {k: "resident-0001.safetensors" for k in res}
    del res

cfg = json.load(open(os.path.join(src, "config.json")))
qcfg = cfg["quantization"]
layers = sorted({int(k.split(".")[3]) for k in src_map if ".switch_mlp." in k})
shards = {}
for lid in layers:
    pre = f"language_model.model.layers.{lid}.mlp.switch_mlp"
    tensors = {}
    for p in ("gate_proj", "up_proj", "down_proj"):
        f = os.path.join(src, src_map[f"{pre}.{p}.weight"])
        if f not in shards:
            shards[f] = mx.load(f)
        s = shards[f]
        q = qcfg[f"{pre}.{p}"]
        w = mx.dequantize(s[f"{pre}.{p}.weight"], s[f"{pre}.{p}.scales"], s[f"{pre}.{p}.biases"],
                          group_size=q["group_size"], bits=q["bits"])
        if MSE:
            parts = [fit_mse(w[e], group, bits, s[f"{pre}.{p}.scales"].dtype) for e in range(w.shape[0])]
            wq, sc, bi = (mx.stack([t[i] for t in parts]) for i in range(3))
        else:
            wq, sc, bi = mx.quantize(w, group_size=group, bits=bits)
        mx.eval(wq, sc, bi)
        tensors.update({f"{pre}.{p}.weight": wq, f"{pre}.{p}.scales": sc, f"{pre}.{p}.biases": bi})
        for c in (qcfg, cfg.get("quantization_config", {})):
            c[f"{pre}.{p}"] = {"group_size": group, "bits": bits, "mode": "affine"}
    name = f"experts-{lid:02d}.safetensors"
    mx.save_safetensors(os.path.join(out, name), tensors)
    weight_map.update({k: name for k in tensors})
    print(f"layer {lid}: {sum(t.nbytes for t in tensors.values()) / 1e6:.0f} MB", flush=True)
    del tensors

json.dump({"metadata": {}, "weight_map": weight_map}, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
missing = set(src_map) - set(weight_map)
assert not missing, f"keys lost: {sorted(missing)[:5]}"
print("done:", out, f"{sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out) if f.endswith('.safetensors')) / 1e9:.2f} GB")
