"""Faster expert streaming for mlx-vlm offloaded MoE models (decode path).

Profiling the built-in engine (128E Inkling, 3 GB LRU) showed ~75% of each token was overhead, not SSD:
  - every layer pass mx.stack-copied the 8 selected experts into a fresh array (~1.3 GB copied per token)
  - every miss re-ran mx.load() on a whole 446 MB layer file to get fresh lazy handles
  - each expert's 9 tensors were scattered across the file (9 small reads per miss)
This store instead:
  - repacks experts once into expert-major files: one contiguous block per expert -> one pread per miss
  - keeps per-layer *slot arrays* [slots, ...] that gather_qmm indexes directly -> no stacking copies
  - fills missed experts with one scatter per tensor, reading misses in parallel threads
Prefill (many tokens at once) still uses mlx-vlm's original path; only single-token decode is replaced.

Usage:
    from fast_store import enable
    model, processor = load(offload_dir, expert_cache_gb=0.2)   # built-in store only serves prefill now
    store = enable(model, offload_dir, cache_gb=3.0)
"""
import json, os, struct, time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np
from mlx_vlm.models.inkling2.language import _route
from mlx_vlm.models.switch_layers import OffloadedSwitchGLU

PROJ = ("gate_proj", "up_proj", "down_proj")
KINDS = ("weight", "scales", "biases")
NP = {"U32": np.uint32, "BF16": np.uint16, "F16": np.float16, "F32": np.float32}
MX = {"U32": mx.uint32, "BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32}


def _header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def repack_expert_major(offload_dir):
    """experts/layer_XXXX.safetensors -> experts_packed/layer_XXXX.bin (+ layout.json); idempotent."""
    out_dir = os.path.join(offload_dir, "experts_packed")
    layout_path = os.path.join(out_dir, "layout.json")
    if os.path.exists(layout_path):
        return json.load(open(layout_path))
    os.makedirs(out_dir, exist_ok=True)
    layout = None
    for name in sorted(os.listdir(os.path.join(offload_dir, "experts"))):
        lid = int(name.split("_")[1].split(".")[0])
        src = os.path.join(offload_dir, "experts", name)
        base, h = _header(src)
        n_exp = 1 + max(int(k.split(".")[0][1:]) for k in h if k.startswith("e"))
        if layout is None:  # same shapes for every expert and layer
            off, tensors = 0, []
            for p in PROJ:
                for k in KINDS:
                    t = h.get(f"e0.{p}.{k}")
                    if t is None:
                        continue
                    nbytes = t["data_offsets"][1] - t["data_offsets"][0]
                    tensors.append({"name": f"{p}.{k}", "dtype": t["dtype"], "shape": t["shape"], "offset": off, "nbytes": nbytes})
                    off += nbytes
            layout = {"block_bytes": off, "num_experts": n_exp, "tensors": tensors, "layers": []}
        with open(src, "rb") as f, open(os.path.join(out_dir, f"layer_{lid:04d}.bin"), "wb") as out:
            for j in range(n_exp):
                for t in layout["tensors"]:
                    a, b = h[f"e{j}.{t['name']}"]["data_offsets"]
                    f.seek(base + a); out.write(f.read(b - a))
        layout["layers"].append(lid)
    json.dump(layout, open(layout_path, "w"), indent=1)
    return layout


class FastStore:
    def __init__(self, offload_dir, cache_gb, threads=8):
        self.layout = repack_expert_major(offload_dir)
        self.block = self.layout["block_bytes"]
        n_layers = len(self.layout["layers"])
        # ponytail: same slot count for every layer; looped layers (3 passes) might deserve more -> weight by routes later
        self.slots = max(8, int(cache_gb * 1e9 / (n_layers * self.block)))
        self.fds = {lid: os.open(os.path.join(offload_dir, "experts_packed", f"layer_{lid:04d}.bin"), os.O_RDONLY)
                    for lid in self.layout["layers"]}
        self.arrays = {lid: {t["name"]: mx.zeros([self.slots] + t["shape"], dtype=MX[t["dtype"]]) for t in self.layout["tensors"]}
                       for lid in self.layout["layers"]}
        mx.eval([a for d in self.arrays.values() for a in d.values()])
        self.where = {lid: OrderedDict() for lid in self.layout["layers"]}  # expert -> slot, in LRU order
        self.pool = ThreadPoolExecutor(threads)
        self.hits = self.misses = 0
        self.bytes_read = 0
        self.prof = None  # set to collections.defaultdict(float) to time decode phases
        self.pending = {}  # (layer, expert) -> Future[bytes] from prefetch
        self.prefetch_used = self.prefetch_wasted = self.sync_reads = self.overflow = 0
        self.decode_tokens = self.prefill_tokens = 0  # live counters for the cockpit
        self.io_wait_s = 0.0
        self.recorder = None  # list -> append (pass, layer, experts, hidden fp16) per decode pass (research/training data)
        self.predictor = None  # predictor.ExpertPredictor -> replaces the router-reuse prefetch guess
        self.experts_k = 8     # experts per token (set by enable), for reporting
        self.routers, self.order, self.pos, self.prefetch_on, self.misaligned = {}, [], 0, False, False

    def _read(self, lid, j):  # runs in worker threads: plain bytes only (MLX arrays must be made on the main thread)
        return os.pread(self.fds[lid], self.block, j * self.block)

    def _to_mx(self, buf):
        out = {}
        for t in self.layout["tensors"]:
            a = np.frombuffer(buf, NP[t["dtype"]], t["nbytes"] // np.dtype(NP[t["dtype"]]).itemsize, t["offset"]).reshape(t["shape"])
            out[t["name"]] = mx.array(a).view(MX[t["dtype"]]) if t["dtype"] == "BF16" else mx.array(a)
        return out

    def slots_for(self, lid, experts):
        """Make every expert in `experts` resident; return {expert: slot}. Evicts least-recently-used slots."""
        where = self.where[lid]
        need = [int(j) for j in experts]
        missing = [j for j in need if j not in where]
        self.hits += len(need) - len(missing); self.misses += len(missing)
        # prefetched reads for this layer: use the ones we need, drop the wrong guesses
        ready = {}
        for key in [k for k in self.pending if k[0] == lid]:
            fut = self.pending.pop(key)
            if key[1] in missing:
                t = time.perf_counter(); ready[key[1]] = fut.result(); self.io_wait_s += time.perf_counter() - t
                self.prefetch_used += 1
            else:
                self.prefetch_wasted += 1
        for j in need:
            if j in where:
                where.move_to_end(j)
        if missing:
            used = set(where.values())
            free = [s for s in range(self.slots) if s not in used]
            protected = set(need)
            victims = [j for j in where if j not in protected]
            targets = []
            for _ in missing:
                if free:
                    targets.append(free.pop())
                else:
                    v = victims.pop(0); targets.append(where.pop(v))
            cold = [j for j in missing if j not in ready]
            t = time.perf_counter()
            ready.update(zip(cold, self.pool.map(lambda j: self._read(lid, j), cold)))
            self.io_wait_s += time.perf_counter() - t  # time the token waited for the SSD (0 with perfect prefetch)
            self.sync_reads += len(cold)
            loaded = [self._to_mx(ready[j]) for j in missing]
            self.bytes_read += len(missing) * self.block
            idx = mx.array(targets)
            arrs = self.arrays[lid]
            for name in arrs:  # one scatter per tensor for all misses of this call
                arrs[name][idx] = mx.stack([e[name] for e in loaded])
            for j, s in zip(missing, targets):
                where[j] = s
        return {j: where[j] for j in need}

    def prefetch(self, lid, experts):
        """Start background reads for predicted experts of an upcoming layer pass (bytes only, no slot changes)."""
        for j in experts:
            j = int(j)
            if j not in self.where[lid] and (lid, j) not in self.pending:
                self.pending[(lid, j)] = self.pool.submit(self._read, lid, j)

    def stats(self):
        total = self.hits + self.misses
        return {"slots_per_layer": self.slots, "cache_gb": round(self.slots * self.block * len(self.fds) / 1e9, 2),
                "hits": self.hits, "misses": self.misses, "hit_rate": self.hits / total if total else None,
                "gb_read": round(self.bytes_read / 1e9, 2), "prefetch_used": self.prefetch_used,
                "prefetch_wasted": self.prefetch_wasted, "sync_reads": self.sync_reads,
                "prefetch_cover": self.prefetch_used / self.misses if self.misses else None,
                "prefetch_on": self.prefetch_on, "misaligned": self.misaligned, "multi_token_overflow": self.overflow,
                "decode_tokens": self.decode_tokens, "prefill_tokens": self.prefill_tokens,
                "io_wait_s": round(self.io_wait_s, 2),
                "predictor": self.predictor.stats() if self.predictor is not None
                else {"mode": f"router top-{self.experts_k}" if self.prefetch_on else "off"}}


_original_call = OffloadedSwitchGLU.__call__


def _fast_call(self, x, indices):
    store = getattr(self, "_fast", None)
    K, D = indices.shape[-1], x.shape[-1]
    xf = x.reshape(-1, D)
    if store is None:
        return _original_call(self, x, indices)
    if xf.shape[0] > MAX_FAST_TOKENS:  # prefill: original path, but finish this layer now so its experts can be
        if store.order and self.layer_id == store.order[0]:
            store.prefill_tokens += xf.shape[0]  # first MoE layer of a forward pass: count the chunk once
        out = _original_call(self, x, indices)  # freed; otherwise a long prompt keeps every layer's experts (~10.7 GB)
        mx.eval(out)                             # alive until the end of the chunk
        return out
    if store.order and store.pos == 0:
        store.decode_tokens += xf.shape[0]  # first pass of a decode step: one token per row
    if xf.shape[0] > 1:
        return _fast_call_multi(self, store, x, xf, indices, K, D)
    prof = store.prof  # dict when profiling (adds syncs), else None
    if prof is not None:
        import time; t0 = time.perf_counter()
    # which layer pass comes next (48 per token: layers 0-5, 6-17 three times, 18-23)
    if store.prefetch_on and store.order[store.pos] != self.layer_id:
        store.prefetch_on = False; store.misaligned = True  # pass counter lost sync: stop guessing (speed only, never correctness)
    nxt_pos = (store.pos + 1) % len(store.order) if store.order else 0
    store.pos = nxt_pos
    pred = None
    if store.prefetch_on and store.predictor is None and nxt_pos != 0:  # pass 0 = next token: no hidden state yet
        r = store.routers[store.order[nxt_pos]]
        # guess the next pass's experts by running its router on this pass's MoE input
        pred, _ = _route(xf, r.gate_weight, r.e_score_correction_bias, r.top_k, r.route_scale)
        mx.eval(indices, pred)  # one sync for both
        store.prefetch(store.order[nxt_pos], np.asarray(pred).reshape(-1))
    idx = np.asarray(indices).reshape(-1)  # sync: needed to know what to load
    if store.prefetch_on and store.predictor is not None:  # online-learning predictor (app/predictor.py)
        cur = (nxt_pos - 1) % len(store.order)
        store.predictor.observe(cur, idx)              # learn from the pass it predicted last time
        if nxt_pos != 0:
            h = np.array(xf.astype(mx.float32)).reshape(-1)  # already evaluated (the router needed it)
            store.prefetch(store.order[nxt_pos], store.predictor.predict(cur, h))
    if store.recorder is not None:  # xf is already evaluated (the router needed it), so this costs a copy only
        store.recorder.append(((store.pos - 1) % len(store.order), self.layer_id, idx.copy(),
                               np.array(xf.astype(mx.float16)).reshape(-1)))
    if prof is not None:
        t1 = time.perf_counter()
    slot = store.slots_for(self.layer_id, idx)
    local = mx.array([slot[int(j)] for j in idx], dtype=mx.uint32)
    arrs = store.arrays[self.layer_id]
    if prof is not None:
        mx.eval(list(arrs.values())); t2 = time.perf_counter()

    def proj(value, p, quant):
        group_size, bits, mode = quant
        return mx.gather_qmm(value, arrs[f"{p}.weight"], arrs[f"{p}.scales"], arrs.get(f"{p}.biases"),
                             rhs_indices=local, transpose=True, group_size=group_size, bits=bits, mode=mode)

    gate = proj(xf, "gate_proj", self.gate_quant)
    up = proj(xf, "up_proj", self.up_quant)
    out = proj(self.activation(up, gate), "down_proj", self.down_quant)
    if store.prefetch_on:
        mx.async_eval(out)  # start the GPU now, so it computes while the prefetch threads read from the SSD
    if prof is not None:
        mx.eval(out); t3 = time.perf_counter()
        prof["wait_for_router"] += t1 - t0; prof["read_and_fill_slots"] += t2 - t1; prof["expert_compute"] += t3 - t2
    return out.squeeze(-2).astype(x.dtype).reshape(*x.shape[:-1], K, D)


MAX_FAST_TOKENS = 8  # speculative verify passes carry 2..8 tokens; longer = prefill, which keeps the original path


def _fast_call_multi(self, store, x, xf, indices, K, D):
    """Same as the single-token path, for a short block of tokens (speculative verification):
    all routed experts of the block go into the slots together, one gather_qmm per projection."""
    if store.prefetch_on and store.order[store.pos] != self.layer_id:
        store.prefetch_on = False; store.misaligned = True
    nxt_pos = (store.pos + 1) % len(store.order) if store.order else 0
    store.pos = nxt_pos
    if store.prefetch_on and nxt_pos != 0:
        r = store.routers[store.order[nxt_pos]]
        pred, _ = _route(xf, r.gate_weight, r.e_score_correction_bias, r.top_k, r.route_scale)
        mx.eval(indices, pred)
        store.prefetch(store.order[nxt_pos], np.unique(np.asarray(pred)))
    idx = np.asarray(indices).reshape(-1, K)
    uniq = np.unique(idx)
    if len(uniq) > store.slots:  # block routes to more experts than a layer has slots: can't hold them all at once
        store.overflow += 1
        return _original_call(self, x, indices)
    slot = store.slots_for(self.layer_id, uniq)
    local = mx.array(np.vectorize(lambda j: slot[int(j)])(idx), dtype=mx.uint32)  # [N, K]
    arrs = store.arrays[self.layer_id]

    def proj(value, p, quant):
        group_size, bits, mode = quant
        return mx.gather_qmm(value, arrs[f"{p}.weight"], arrs[f"{p}.scales"], arrs.get(f"{p}.biases"),
                             rhs_indices=local, transpose=True, group_size=group_size, bits=bits, mode=mode)

    xe = xf[:, None, None, :]                                  # [N, 1, 1, D] broadcast against [N, K] slot ids
    gate = proj(xe, "gate_proj", self.gate_quant)              # [N, K, 1, I]
    up = proj(xe, "up_proj", self.up_quant)
    out = proj(self.activation(up, gate), "down_proj", self.down_quant)  # [N, K, 1, D]
    if store.prefetch_on:
        mx.async_eval(out)
    return out.squeeze(-2).astype(x.dtype).reshape(*x.shape[:-1], K, D)


def enable(model, offload_dir, cache_gb=3.0, prefetch=False, experts_per_token=None, learned_prefetch=None):
    """learned_prefetch: None (router reuse) or dict(k_predict=8, lr=0.05) for the online-learning predictor."""
    store = FastStore(offload_dir, cache_gb)
    n = 0
    for _, m in model.named_modules():
        if isinstance(m, OffloadedSwitchGLU):
            # mlx-vlm 0.8.1 bug: SparseMoE's 2..8-token path reads switch_mlp.down_proj.mode, which the offloaded layer
            # lacks -> AttributeError on every speculative verify. None makes that check fall through to switch_mlp().
            m.down_proj = None
            simple = all(getattr(m, a) is None for a in ("gate_scale", "out_scale", "gate_bias", "up_bias", "down_bias"))
            if simple and m.gate_quant[2] == "affine":  # ponytail: NVFP4 global scales / per-expert biases not handled -> original path
                m._fast = store; n += 1
        if type(m).__name__ == "SparseMoE" and isinstance(getattr(m, "switch_mlp", None), OffloadedSwitchGLU):
            store.routers[m.switch_mlp.layer_id] = m
            if experts_per_token:
                m.top_k = experts_per_token  # fewer experts per token: less compute and fewer SSD reads
    # ponytail: Inkling-specific pass order (layer visits incl. loop passes); other models -> prefetch off
    store.order = list(getattr(model.language_model.model, "layer_indices", []))
    store.experts_k = experts_per_token or 8
    store.prefetch_on = prefetch and len(store.order) > 0 and all(l in store.routers for l in store.order)
    if store.prefetch_on and learned_prefetch is not None:
        from predictor import ExpertPredictor
        R = {l: (np.array(m.gate_weight.astype(mx.float32)), np.array(m.e_score_correction_bias.astype(mx.float32)))
             for l, m in store.routers.items()}
        store.predictor = ExpertPredictor(R, store.order, **learned_prefetch)
    OffloadedSwitchGLU.__call__ = _fast_call
    store.patched_layers = n
    return store
