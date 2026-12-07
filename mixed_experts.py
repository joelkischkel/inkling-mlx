"""Hot experts at 3 bits, cold experts at 2 bits, all in RAM (128E Inkling, mlx-vlm 0.8.1).

Build (in place, on a requant.py 2-bit output dir):
    ~/InklingData/venv-mlx/bin/python app/mixed_experts.py SRC_3BIT_DIR TWO_BIT_DIR COUNTS_JSON [HOT_PER_LAYER]
  - per layer, the HOT_PER_LAYER (default 32) most-routed experts (COUNTS_JSON: {layer: [count per expert]})
    are copied unchanged from the 3-bit source into hot3-XX.safetensors
  - the 2-bit expert stack in experts-XX.safetensors is cut down to the cold experts
  - hot_experts.json lists the hot ids; the dir stops loading without this module

Use: `import mixed_experts` before mlx_vlm.load(dir): dirs with hot_experts.json get both stacks attached.
Each MoE call runs the routes through both stacks and keeps the right one per route.
Both stacks compute all K routes (2x expert reads, no CPU sync): 8.6 tok/s vs 11.4 for all-2-bit.
"""
import json, os, sys

import mlx.core as mx
import mlx.nn as nn
import mlx_vlm.utils as vu
from mlx_vlm.models.switch_layers import SwitchGLU

PROJ = ("gate_proj", "up_proj", "down_proj")
PRE = "language_model.model.layers.{}.mlp.switch_mlp"


class MixedGLU(nn.Module):
    def __init__(self, cold, hot, hot_ids, n_experts):
        super().__init__()
        self.cold, self.hot = cold, hot
        is_hot = [False] * n_experts
        local = [0] * n_experts
        for i, j in enumerate(hot_ids):
            is_hot[j], local[j] = True, i
        cold_ids = [j for j in range(n_experts) if not is_hot[j]]
        for i, j in enumerate(cold_ids):
            local[j] = i
        self._is_hot, self._local = mx.array(is_hot), mx.array(local, dtype=mx.uint32)

    @property
    def down_proj(self):  # SparseMoE peeks at switch_mlp.down_proj.mode
        return self.cold.down_proj

    def __call__(self, x, indices):
        # Tried: on decode, sync once and send each route only to its own stack. Same tokens, but 7.9 vs 8.6 tok/s:
        # the per-layer sync costs more than the doubled expert reads.
        ih, loc = self._is_hot[indices], self._local[indices]
        zero = mx.zeros_like(loc)
        out_cold = self.cold(x, mx.where(ih, zero, loc))
        out_hot = self.hot(x, mx.where(ih, loc, zero))
        return mx.where(ih[..., None], out_hot, out_cold)


def attach(model, model_path):
    meta = json.load(open(os.path.join(model_path, "hot_experts.json")))
    n = 0
    for name, m in model.named_modules():
        if type(m).__name__ != "SparseMoE" or not isinstance(m.switch_mlp, SwitchGLU):
            continue
        lid = name.split(".layers.")[1].split(".")[0]
        ids = meta["hot"][lid]
        cold = m.switch_mlp
        hot = SwitchGLU(cold.gate_proj["weight"].shape[-1] * 32 // meta["cold_bits"], cold.gate_proj["scales"].shape[-2],
                        len(ids), activation=cold.activation)
        nn.quantize(hot, group_size=meta["group_size"], bits=meta["hot_bits"])
        w = mx.load(os.path.join(model_path, f"hot3-{int(lid):02d}.safetensors"))
        hot.load_weights([(k.split("switch_mlp.")[1], v) for k, v in w.items()])
        mx.eval(hot.parameters())
        m.switch_mlp = MixedGLU(cold, hot, ids, meta["n_experts"])
        n += 1
    model.mixed_layers = n
    return n


_orig_load_model = vu.load_model


def _load_model(model_path, *args, **kwargs):
    if not os.path.exists(os.path.join(str(model_path), "hot_experts.json")):
        return _orig_load_model(model_path, *args, **kwargs)
    kwargs["strict"] = False  # cold stacks have fewer experts than the config's 128 -> skip the shape check
    model = _orig_load_model(model_path, *args, **kwargs)
    attach(model, str(model_path))
    return model


vu.load_model = _load_model


def build(src, dst, counts_path, hot_n=32):
    counts = json.load(open(counts_path))
    src_map = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    cfg = json.load(open(os.path.join(dst, "config.json")))
    n_exp = cfg["text_config"]["n_routed_experts"]
    meta = {"hot": {}, "n_experts": n_exp, "hot_bits": 3, "cold_bits": 2, "group_size": 64}
    shards = {}
    for lid in sorted(int(k) for k in counts):
        c = counts[str(lid)]
        hot = sorted(sorted(range(n_exp), key=lambda j: -c[j])[:hot_n])
        cold = [j for j in range(n_exp) if j not in set(hot)]
        pre = PRE.format(lid)
        f = os.path.join(src, src_map[f"{pre}.gate_proj.weight"])
        shards.setdefault(f, mx.load(f))
        hi = mx.array(hot)
        hot_t = {f"{pre}.{p}.{k}": shards[f][f"{pre}.{p}.{k}"][hi] for p in PROJ for k in ("weight", "scales", "biases")}
        mx.save_safetensors(os.path.join(dst, f"hot3-{lid:02d}.safetensors"), hot_t)
        cf = os.path.join(dst, f"experts-{lid:02d}.safetensors")
        two = mx.load(cf)
        assert two[f"{pre}.gate_proj.weight"].shape[0] == n_exp, f"layer {lid} already split"
        ci = mx.array(cold)
        cold_t = {k: v[ci] for k, v in two.items()}
        mx.eval(cold_t)
        del two
        mx.save_safetensors(cf + ".tmp.safetensors", cold_t)
        os.replace(cf + ".tmp.safetensors", cf)
        meta["hot"][str(lid)] = hot
        share = sum(c[j] for j in hot) / sum(c)
        print(f"layer {lid}: hot {len(hot)} experts carry {share:.0%} of routes", flush=True)
    json.dump(meta, open(os.path.join(dst, "hot_experts.json"), "w"))
    print("done:", dst)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 32)
