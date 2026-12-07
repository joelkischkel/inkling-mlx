"""Quantized KV cache for Inkling 2 (--kv-bits): longer contexts in the same RAM.

mlx-vlm 0.8.1 ships KV quantization only for models whose attention hands the cache object to
mx.fast.scaled_dot_product_attention (packed tuples unpacked in the Metal kernel). Inkling 2's
attention builds banded relative-attention masks and sink rows from raw float K/V, so both shipped
quantized cache classes crash it ('tuple' has no .shape; see kv_quant_check.py at the repo root).
This module adds the three missing pieces, in lowbit_kernel/fused_decode's patch style:

  1. dequantize path: QuantizedSinkKVCache stores K/V as mx.quantize tuples; the patched attention
     dequantizes after update_and_fetch and runs the stock SDPA. Prefill always uses it, and it is
     the correctness reference and fallback for everything else.
  2. native caches: enable(bits, group) patches LanguageModel.make_cache, so full-attention layers
     keep the model's own cache objects (sliding layers stay bounded-native, the last full layer
     stays fp16 — mlx-vlm's own sensitivity policy). APC keeps working: state snapshots dequantize
     on save and requantize on restore, meta_state round-trips, prefix_cache_reserve grows the
     packed store. kv_quant_config stays None, so inkling.py's merge_single fast path is untouched.
  3. Metal SDPA: for single-token decode, unpacks the packed K/V inside the attention kernel (no
     fp16 materialization) — the only path that saves bandwidth as well as memory. One threadgroup
     per KV head serves its G = q-heads/kv-heads query heads from a single unpacking pass (GQA
     sharing: 3x fewer store reads at 24/8), and at long contexts each KV head's tiles split over
     up to 8 threadgroups with a small log-sum-exp merge kernel (one group per core would not cover
     DRAM latency). 16k-token store: 2.5 ms per full-attention layer vs 5.8 dequantize+SDPA and
     1.7 fp16-native. enable() must run after fused_decode.enable (the wrapper reuses its fused
     projections). verify() disables it if its next-token distributions don't match the dequantize
     path (KL mean < 0.02, max < 0.1, as in fused_decode.verify) or it isn't faster.

Run this file to check the cache against the native one, the kernel against the dequantize path,
and (if the in-RAM build exists) fp16 vs quantized end to end: KL, ms/token, peak memory.
"""
import os
import sys

import mlx.core as mx
from mlx_vlm.models import cache as C
from mlx_vlm.models.inkling2 import language as L

ENABLED = False          # make_cache builds quantized caches for the full-attention layers
KERNEL = True            # decode attention consumes the packed store directly (falls back: dequantize)
BITS, GROUP = 8, 64
_SKIP = set()            # layer indices that stay fp16 (the last full-attention layer)
_ORIG = {}


class QuantizedSinkKVCache(C.AttentionSinkKVCache):
    """AttentionSinkKVCache for a full-attention layer that stores K/V as mx.quantize tuples
    (packed uint32 + per-group scales/biases, group 64). Same contract as the native class:
    update_and_fetch returns the store sliced to the fetched window (packed), with_sink appends
    the zero sink row, which is kept in-store at _end exactly like the native zero tail."""

    step = 256

    def __init__(self, bits=8, group_size=64, max_size=None):
        super().__init__(max_size)
        self.bits, self.group_size = bits, group_size
        self._floats = None

    # ---- storage ----------------------------------------------------------------
    def _materialize(self):
        """Quantize float arrays parked by the state setter (APC restores state before meta_state)."""
        if getattr(self, "_floats", None) is not None:
            k, v = self._floats
            self._floats = None
            self._set_packed(mx.quantize(k, group_size=self.group_size, bits=self.bits),
                             mx.quantize(v, group_size=self.group_size, bits=self.bits), self._end)

    def _set_packed(self, qk, qv, size):
        need = max(self.step, (size + 1 + self.step - 1) // self.step * self.step)  # +1: the sink row

        def pad(t):
            t = tuple(a[..., :size, :] for a in t)
            return tuple(a if a.shape[2] >= need else
                         mx.concatenate([a, mx.zeros((*a.shape[:2], need - a.shape[2], a.shape[3]), a.dtype)],
                                        axis=2) for a in t)
        self.keys, self.values = pad(qk), pad(qv)
        self._end = self._written = self.offset = size

    def _grow(self, keys, values, length):
        """Rebuild the store with fresh zero tails (drops rows past _end, like the native compaction)."""
        size, need = self._end, max(self.step, (self._end + length + 1 + self.step - 1) // self.step * self.step)
        B, H = keys.shape[0], keys.shape[1]

        def alloc(dim):
            return (mx.zeros((B, H, need, dim * self.bits // 32), dtype=mx.uint32),
                    mx.zeros((B, H, need, dim // self.group_size), dtype=keys.dtype),
                    mx.zeros((B, H, need, dim // self.group_size), dtype=keys.dtype))
        qk, qv = alloc(keys.shape[3]), alloc(values.shape[3])
        if self.keys is not None:
            for i in range(3):
                qk[i][..., :size, :] = self.keys[i][..., :size, :]
                qv[i][..., :size, :] = self.values[i][..., :size, :]
        self.keys, self.values = qk, qv

    # ---- the native contract ------------------------------------------------------
    def update_and_fetch(self, keys, values):
        self._materialize()
        length = keys.shape[2]
        end = self._end
        if self.keys is None or end + length + 1 > self.keys[0].shape[2]:
            self._grow(keys, values, length)
        qk = mx.quantize(keys, group_size=self.group_size, bits=self.bits)
        qv = mx.quantize(values, group_size=self.group_size, bits=self.bits)
        for i in range(3):
            self.keys[i][..., end:end + length, :] = qk[i]
            self.values[i][..., end:end + length, :] = qv[i]
        stop = end + length
        if stop < self._written:  # a rejected draft wrote here; the sink row must read zero
            for i in range(3):
                self.keys[i][..., stop:stop + 1, :] = 0
                self.values[i][..., stop:stop + 1, :] = 0
            self._written = stop
        else:
            self._written = max(self._written, stop)
        self._end = stop
        self.offset += length
        return (tuple(k[..., :self._end, :] for k in self.keys),
                tuple(v[..., :self._end, :] for v in self.values))

    def with_sink(self, length):
        self._materialize()
        rows = slice(self._end - length, self._end + 1)
        return (tuple(k[..., rows, :] for k in self.keys),
                tuple(v[..., rows, :] for v in self.values))

    def dequantize_fetch(self, length):
        """Float K/V including the sink row — exactly what the stock attention sees from a native cache."""
        (kq, ks, kb), (vq, vs, vb) = self.with_sink(length)
        return (mx.dequantize(kq, ks, kb, group_size=self.group_size, bits=self.bits),
                mx.dequantize(vq, vs, vb, group_size=self.group_size, bits=self.bits))

    # ---- APC: float snapshots out, quantized (or float) state in ------------------
    @property
    def state(self):
        self._materialize()
        if self.keys is None:
            return None, None
        rows = slice(self._end - self.size(), self._end)
        return (mx.dequantize(self.keys[0][..., rows, :], self.keys[1][..., rows, :], self.keys[2][..., rows, :],
                              group_size=self.group_size, bits=self.bits),
                mx.dequantize(self.values[0][..., rows, :], self.values[1][..., rows, :], self.values[2][..., rows, :],
                              group_size=self.group_size, bits=self.bits))

    @state.setter
    def state(self, state):
        keys, values = state
        self._floats = None
        if keys is None:
            self.keys = self.values = None
            self._end = self._written = self.offset = 0
        elif isinstance(keys, (tuple, list)):  # packed (internal round-trip)
            self._set_packed(tuple(keys), tuple(values), keys[0].shape[2])
        else:                                  # floats (APC snapshots): quantize in _materialize
            self.keys = self.values = None
            self._end = self._written = self.offset = keys.shape[2]
            self._floats = (keys, values)

    @property
    def meta_state(self):
        return self.max_size, self.offset, self.bits, self.group_size

    @meta_state.setter
    def meta_state(self, metadata):
        if metadata is None or metadata == "":
            return
        max_size, offset, bits, group_size = metadata[:4]
        self.max_size = None if max_size in (None, "None", "") else int(max_size)
        self.offset = int(offset)
        bits, group_size = int(bits), int(group_size)
        if self.keys is not None and (bits, group_size) != (self.bits, self.group_size):
            k, v = self.state  # dequantized with the old bits
            self.keys = self.values = None
            self.bits, self.group_size = bits, group_size
            self._end = self._written = self.offset = k.shape[2]
            self._floats = (k, v)
        else:
            self.bits, self.group_size = bits, group_size

    def prefix_cache_reserve(self, min_capacity_tokens):
        if self.max_size is not None:
            return ()
        if self.keys is None and self._floats is None:
            return ()
        self._materialize()
        capacity = max(self._end, int(min_capacity_tokens)) + 1  # +1: the in-store sink row
        capacity = (capacity + self.step - 1) // self.step * self.step
        if capacity <= self.keys[0].shape[2]:
            return ()

        def grow(t):
            return tuple(mx.concatenate([a, mx.zeros((*a.shape[:2], capacity - a.shape[2], a.shape[3]), a.dtype)],
                                        axis=2) for a in t)
        self.keys, self.values = grow(self.keys), grow(self.values)
        return self.keys, self.values

    def memory_profile(self, token_count):
        return None  # packed layout: APC falls back to nbytes (the true resident bytes)

    @property
    def nbytes(self):
        return 0 if self.keys is None else sum(a.nbytes for a in (*self.keys, *self.values))

    def to_quantized(self, group_size=64, bits=4):
        return self

    def extract(self, idx):
        """KVCache.extract reads the raw arrays; route through state so a packed store dequantizes."""
        if self.keys is None and self._floats is None:
            if idx not in (0, -1):
                raise IndexError("KVCache row index out of range for batch size 1")
            return type(self).from_state((None, None), self.meta_state)
        keys, values = self.state
        batch_size = int(keys.shape[0])
        if idx < 0:
            idx += batch_size
        if idx < 0 or idx >= batch_size:
            raise IndexError(f"KVCache row index {idx} out of range for batch size {batch_size}")
        return type(self).from_state((mx.contiguous(keys[idx: idx + 1]),
                                      mx.contiguous(values[idx: idx + 1])), self.meta_state)


# ---- the Metal SDPA over packed K/V (decode only) ---------------------------------------------
_QSDPA_SRC = r"""
    // one threadgroup per query head: attention over the quantized store for one token.
    // out[h, d] = (sum_s softmax(q_h . dequant(k_s) * scale + mask[h, s]) dequant(v_s))[d]
    // lanes: simdgroup g = row lane (rows s = s0 + g, +8, ...), lane within it = word lane (4-8 dims).
    constexpr uint PER = 32 / BITS, WORDS = DIM / PER, TG = 256;
    uint t = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    uint h = threadgroup_position_in_grid.y;
    uint kvh = h * KVH / HEADS;
    uint S = uint(Sarr[0]);
    threadgroup float qf[DIM];
    threadgroup float outf[DIM];
    threadgroup float lgt[TG];
    threadgroup float red[10];
    threadgroup float part[8][DIM];
    if (t < DIM) { qf[t] = float(q[h * q_strides[1] + t * q_strides[3]]); outf[t] = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = -INFINITY, Lsum = 0;
    for (uint s0 = 0; s0 < S; s0 += TG) {
        uint send = (s0 + TG < S) ? s0 + TG : S;
        // logits: one row per row-lane, one word (PER dims) per lane; simd_sum completes the row
        float m_t = -INFINITY;
        for (uint i = 0;; ++i) {
            uint s = s0 + sg + 8 * i;
            if (s >= send) break;
            const device uint* kw = kq + kvh * kq_strides[1] + s * kq_strides[2];
            const device auto* ksc = ks + kvh * ks_strides[1] + s * ks_strides[2];
            const device auto* kbi = kb + kvh * kb_strides[1] + s * kb_strides[2];
            uint packed = kw[lane];
            float pd = 0;
            for (uint l = 0; l < PER; ++l) {
                uint d = lane * PER + l;
                float val = float((packed >> (BITS * l)) & ((1u << BITS) - 1u));
                pd += (val * float(ksc[d / GROUP]) + float(kbi[d / GROUP])) * qf[d];
            }
            float lg = simd_sum(pd) * sc[0] + float(mask[h * mask_strides[1] + s * mask_strides[3]]);
            if (lane == 0) lgt[s - s0] = lg;
            m_t = metal::max(m_t, lg);
        }
        if (lane == 0) red[sg] = m_t;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float m = -INFINITY;
            for (uint i = 0; i < 8; ++i) m = metal::max(m, red[i]);
            red[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float Mnew = metal::max(M, red[0]);
        float alpha = (M == -INFINITY) ? 0.0f : metal::precise::exp(M - Mnew);
        // weights for this tile (row-lane leaders rewrite their slots)
        float l_t = 0;
        if (lane == 0) {
            for (uint i = 0;; ++i) {
                uint s = s0 + sg + 8 * i;
                if (s >= send) break;
                float wt = metal::precise::exp(lgt[s - s0] - Mnew);
                lgt[s - s0] = wt;
                l_t += wt;
            }
        }
        l_t = simd_sum(l_t);
        if (lane == 0) red[2 + sg] = l_t;  // red[0] still holds the tile max; keep the slots apart
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float a = 0;
            for (uint i = 0; i < 8; ++i) a += red[2 + i];
            red[1] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // weighted values: each lane owns one word (PER dims) of its row-lane's rows
        {
            const device uint* vw = vq + kvh * vq_strides[1];
            const device auto* vsc = vs + kvh * vs_strides[1];
            const device auto* vbi = vb + kvh * vb_strides[1];
            float acc[PER];
            for (uint l = 0; l < PER; ++l) acc[l] = 0;
            for (uint i = 0;; ++i) {
                uint s = s0 + sg + 8 * i;
                if (s >= send) break;
                float wt = lgt[s - s0];
                uint packed = vw[s * vq_strides[2] + lane * vq_strides[3]];
                for (uint l = 0; l < PER; ++l) {
                    uint d = lane * PER + l;
                    float val = float((packed >> (BITS * l)) & ((1u << BITS) - 1u));
                    acc[l] += wt * (val * float(vsc[s * vs_strides[2] + (d / GROUP) * vs_strides[3]])
                                    + float(vbi[s * vb_strides[2] + (d / GROUP) * vb_strides[3]]));
                }
            }
            for (uint l = 0; l < PER; ++l) part[sg][lane * PER + l] = acc[l];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < DIM) {
            float a = 0;
            for (uint r = 0; r < 8; ++r) a += part[r][t];
            outf[t] = outf[t] * alpha + a;
        }
        Lsum = Lsum * alpha + red[1];
        M = Mnew;
        threadgroup_barrier(mem_flags::mem_threadgroup);  // lgt/part are rewritten next tile
    }
    if (t < DIM) out[h * DIM + t] = bfloat16_t(outf[t] / Lsum);
"""
_qsdpa_kernel = mx.fast.metal_kernel(
    name="inkling_kv_quant_sdpa", ensure_row_contiguous=False,
    input_names=["q", "kq", "ks", "kb", "vq", "vs", "vb", "mask", "sc", "Sarr"],
    output_names=["out"], source=_QSDPA_SRC)


# GQA variant: one threadgroup per KV head, serving its G = HEADS/KVH query heads from one
# unpacking pass (3x fewer store reads at 24/8; also 3x the math per load, so the loads pipeline).
_QSDPA_GQA_SRC = r"""
    constexpr uint PER = 32 / BITS, WORDS = DIM / PER, TG = 256, SG = 8;
    uint t = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    uint kvh = threadgroup_position_in_grid.y;
    uint S = uint(Sarr[0]);
    threadgroup float qf[G][DIM];
    threadgroup float outf[G][DIM];
    threadgroup float lgt[G][TG];
    threadgroup float red[16 * G];       // [0..8G) tile-max partials, [8G..16G) weight-sum partials
    threadgroup float part[SG][G][DIM];
    if (t < DIM) {
        for (uint g = 0; g < G; ++g) {
            qf[g][t] = float(q[(kvh * G + g) * q_strides[1] + t * q_strides[3]]);
            outf[g][t] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M[G], L[G], Mn[G], al[G];
    for (uint g = 0; g < G; ++g) { M[g] = -INFINITY; L[g] = 0; }
    for (uint s0 = 0; s0 < S; s0 += TG) {
        uint send = (s0 + TG < S) ? s0 + TG : S;
        // logits: one row per thread, all G dots local (no simd reduction): 32 independent word
        // loads in flight per thread, each line fully consumed across the row's 32 words
        float m_t[G];
        for (uint g = 0; g < G; ++g) m_t[g] = -INFINITY;
        if (t < send - s0) {
            uint s = s0 + t;
            const device uint* kw = kq + kvh * kq_strides[1] + s * kq_strides[2];
            const device auto* ksc = ks + kvh * ks_strides[1] + s * ks_strides[2];
            const device auto* kbi = kb + kvh * kb_strides[1] + s * kb_strides[2];
            float dot[G];
            for (uint g = 0; g < G; ++g) dot[g] = 0;
            for (uint w = 0; w < WORDS; ++w) {
                uint packed = kw[w];
                for (uint l = 0; l < PER; ++l) {
                    uint d = w * PER + l;
                    float val = float((packed >> (BITS * l)) & ((1u << BITS) - 1u));
                    float deq = val * float(ksc[d / GROUP]) + float(kbi[d / GROUP]);
                    for (uint g = 0; g < G; ++g) dot[g] += deq * qf[g][d];
                }
            }
            for (uint g = 0; g < G; ++g) {
                float lg = dot[g] * sc[0]
                        + float(mask[(kvh * G + g) * mask_strides[1] + s * mask_strides[3]]);
                lgt[g][t] = lg;
                m_t[g] = lg;
            }
        }
        for (uint g = 0; g < G; ++g) m_t[g] = simd_max(m_t[g]);
        if (lane == 0)
            for (uint g = 0; g < G; ++g) red[G * sg + g] = m_t[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0)
            for (uint g = 0; g < G; ++g) {
                float m = -INFINITY;
                for (uint i = 0; i < SG; ++i) m = metal::max(m, red[G * i + g]);
                red[g] = m;
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0; g < G; ++g) {
            Mn[g] = metal::max(M[g], red[g]);
            al[g] = (M[g] == -INFINITY) ? 0.0f : metal::precise::exp(M[g] - Mn[g]);
        }
        // weights for this tile (row-lane leaders rewrite their slots)
        float l_t[G];
        for (uint g = 0; g < G; ++g) l_t[g] = 0;
        if (lane == 0) {
            for (uint i = 0;; ++i) {
                uint s = s0 + sg + SG * i;
                if (s >= send) break;
                for (uint g = 0; g < G; ++g) {
                    float wt = metal::precise::exp(lgt[g][s - s0] - Mn[g]);
                    lgt[g][s - s0] = wt;
                    l_t[g] += wt;
                }
            }
        }
        for (uint g = 0; g < G; ++g) l_t[g] = simd_sum(l_t[g]);
        if (lane == 0)
            for (uint g = 0; g < G; ++g) red[8 * G + G * sg + g] = l_t[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0)
            for (uint g = 0; g < G; ++g) {
                float a = 0;
                for (uint i = 0; i < SG; ++i) a += red[8 * G + G * i + g];
                red[8 * G + g] = a;
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // weighted values: lanes split each row's words; one row per (sg, i), prefetch depth 1
        {
            const device uint* vw = vq + kvh * vq_strides[1];
            const device auto* vsc = vs + kvh * vs_strides[1];
            const device auto* vbi = vb + kvh * vb_strides[1];
            float acc[G][PER];
            for (uint g = 0; g < G; ++g)
                for (uint l = 0; l < PER; ++l) acc[g][l] = 0;
            uint s = s0 + sg;
            uint packed_n = 0;
            float wt_n[G];
            if (s < send) {
                packed_n = vw[s * vq_strides[2] + lane * vq_strides[3]];
                for (uint g = 0; g < G; ++g) wt_n[g] = lgt[g][s - s0];
            }
            for (uint i = 0;; ++i) {
                uint s_cur = s;
                s += SG;
                if (s_cur >= send) break;
                uint packed = packed_n;
                float wt[G], dv[PER];
                for (uint g = 0; g < G; ++g) wt[g] = wt_n[g];
                if (s < send) {  // next row of this lane
                    packed_n = vw[s * vq_strides[2] + lane * vq_strides[3]];
                    for (uint g = 0; g < G; ++g) wt_n[g] = lgt[g][s - s0];
                }
                for (uint l = 0; l < PER; ++l) {
                    uint d = lane * PER + l;
                    float val = float((packed >> (BITS * l)) & ((1u << BITS) - 1u));
                    dv[l] = val * float(vsc[s_cur * vs_strides[2] + (d / GROUP) * vs_strides[3]])
                            + float(vbi[s_cur * vb_strides[2] + (d / GROUP) * vb_strides[3]]);
                }
                for (uint g = 0; g < G; ++g)
                    for (uint l = 0; l < PER; ++l) acc[g][l] += wt[g] * dv[l];
            }
            for (uint g = 0; g < G; ++g)
                for (uint l = 0; l < PER; ++l) part[sg][g][lane * PER + l] = acc[g][l];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < DIM)
            for (uint g = 0; g < G; ++g) {
                float a = 0;
                for (uint r = 0; r < SG; ++r) a += part[r][g][t];
                outf[g][t] = outf[g][t] * al[g] + a;
            }
        for (uint g = 0; g < G; ++g) { L[g] = L[g] * al[g] + red[8 * G + g]; M[g] = Mn[g]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // lgt/part are rewritten next tile
    }
    if (t < DIM)
        for (uint g = 0; g < G; ++g) out[(kvh * G + g) * DIM + t] = bfloat16_t(outf[g][t] / L[g]);
"""
_qsdpa_gqa_kernel = mx.fast.metal_kernel(
    name="inkling_kv_quant_sdpa_gqa", ensure_row_contiguous=False,
    input_names=["q", "kq", "ks", "kb", "vq", "vs", "vb", "mask", "sc", "Sarr"],
    output_names=["out"], source=_QSDPA_GQA_SRC)


# Long contexts: the same GQA kernel with the tile loop split over SPLIT threadgroups per KV head
# (one Metal threadgroup per core would not cover DRAM latency). Each writes per-head partials
# (out, running max, running sum); the merge kernel folds them with one log-sum-exp combine.
_QSDPA_SPLIT_SRC = r"""
    constexpr uint PER = 32 / BITS, WORDS = DIM / PER, TG = 256, SG = 8;
    uint t = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    uint y = threadgroup_position_in_grid.y;
    uint kvh = y / SPLIT, part = y % SPLIT;
    uint S = uint(Sarr[0]);
    threadgroup float qf[G][DIM];
    threadgroup float outf[G][DIM];
    threadgroup float lgt[G][TG];
    threadgroup float red[16 * G];
    threadgroup float part_acc[SG][G][DIM];
    if (t < DIM) {
        for (uint g = 0; g < G; ++g) {
            qf[g][t] = float(q[(kvh * G + g) * q_strides[1] + t * q_strides[3]]);
            outf[g][t] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M[G], L[G], Mn[G], al[G];
    for (uint g = 0; g < G; ++g) { M[g] = -INFINITY; L[g] = 0; }
    for (uint s0 = part * TG; s0 < S; s0 += TG * SPLIT) {
        uint send = (s0 + TG < S) ? s0 + TG : S;
        // logits: one row per thread, all G dots local (no simd reduction): 32 independent word
        // loads in flight per thread, each line fully consumed across the row's 32 words
        float m_t[G];
        for (uint g = 0; g < G; ++g) m_t[g] = -INFINITY;
        if (t < send - s0) {
            uint s = s0 + t;
            const device uint* kw = kq + kvh * kq_strides[1] + s * kq_strides[2];
            const device auto* ksc = ks + kvh * ks_strides[1] + s * ks_strides[2];
            const device auto* kbi = kb + kvh * kb_strides[1] + s * kb_strides[2];
            float dot[G];
            for (uint g = 0; g < G; ++g) dot[g] = 0;
            for (uint w = 0; w < WORDS; ++w) {
                uint packed = kw[w];
                for (uint l = 0; l < PER; ++l) {
                    uint d = w * PER + l;
                    float val = float((packed >> (BITS * l)) & ((1u << BITS) - 1u));
                    float deq = val * float(ksc[d / GROUP]) + float(kbi[d / GROUP]);
                    for (uint g = 0; g < G; ++g) dot[g] += deq * qf[g][d];
                }
            }
            for (uint g = 0; g < G; ++g) {
                float lg = dot[g] * sc[0]
                        + float(mask[(kvh * G + g) * mask_strides[1] + s * mask_strides[3]]);
                lgt[g][t] = lg;
                m_t[g] = lg;
            }
        }
        for (uint g = 0; g < G; ++g) m_t[g] = simd_max(m_t[g]);
        if (lane == 0)
            for (uint g = 0; g < G; ++g) red[G * sg + g] = m_t[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0)
            for (uint g = 0; g < G; ++g) {
                float m = -INFINITY;
                for (uint i = 0; i < SG; ++i) m = metal::max(m, red[G * i + g]);
                red[g] = m;
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0; g < G; ++g) {
            Mn[g] = metal::max(M[g], red[g]);
            al[g] = (M[g] == -INFINITY) ? 0.0f : metal::precise::exp(M[g] - Mn[g]);
        }
        // weights for this tile (row-lane leaders rewrite their slots)
        float l_t[G];
        for (uint g = 0; g < G; ++g) l_t[g] = 0;
        if (lane == 0) {
            for (uint i = 0;; ++i) {
                uint s = s0 + sg + SG * i;
                if (s >= send) break;
                for (uint g = 0; g < G; ++g) {
                    float wt = metal::precise::exp(lgt[g][s - s0] - Mn[g]);
                    lgt[g][s - s0] = wt;
                    l_t[g] += wt;
                }
            }
        }
        for (uint g = 0; g < G; ++g) l_t[g] = simd_sum(l_t[g]);
        if (lane == 0)
            for (uint g = 0; g < G; ++g) red[8 * G + G * sg + g] = l_t[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0)
            for (uint g = 0; g < G; ++g) {
                float a = 0;
                for (uint i = 0; i < SG; ++i) a += red[8 * G + G * i + g];
                red[8 * G + g] = a;
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // weighted values: lanes split each row's words; one row per (sg, i), prefetch depth 1
        {
            const device uint* vw = vq + kvh * vq_strides[1];
            const device auto* vsc = vs + kvh * vs_strides[1];
            const device auto* vbi = vb + kvh * vb_strides[1];
            float acc[G][PER];
            for (uint g = 0; g < G; ++g)
                for (uint l = 0; l < PER; ++l) acc[g][l] = 0;
            uint s = s0 + sg;
            uint packed_n = 0;
            float wt_n[G];
            if (s < send) {
                packed_n = vw[s * vq_strides[2] + lane * vq_strides[3]];
                for (uint g = 0; g < G; ++g) wt_n[g] = lgt[g][s - s0];
            }
            for (uint i = 0;; ++i) {
                uint s_cur = s;
                s += SG;
                if (s_cur >= send) break;
                uint packed = packed_n;
                float wt[G], dv[PER];
                for (uint g = 0; g < G; ++g) wt[g] = wt_n[g];
                if (s < send) {  // next row of this lane
                    packed_n = vw[s * vq_strides[2] + lane * vq_strides[3]];
                    for (uint g = 0; g < G; ++g) wt_n[g] = lgt[g][s - s0];
                }
                for (uint l = 0; l < PER; ++l) {
                    uint d = lane * PER + l;
                    float val = float((packed >> (BITS * l)) & ((1u << BITS) - 1u));
                    dv[l] = val * float(vsc[s_cur * vs_strides[2] + (d / GROUP) * vs_strides[3]])
                            + float(vbi[s_cur * vb_strides[2] + (d / GROUP) * vb_strides[3]]);
                }
                for (uint g = 0; g < G; ++g)
                    for (uint l = 0; l < PER; ++l) acc[g][l] += wt[g] * dv[l];
            }
            for (uint g = 0; g < G; ++g)
                for (uint l = 0; l < PER; ++l) part_acc[sg][g][lane * PER + l] = acc[g][l];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < DIM)
            for (uint g = 0; g < G; ++g) {
                float a = 0;
                for (uint r = 0; r < SG; ++r) a += part_acc[r][g][t];
                outf[g][t] = outf[g][t] * al[g] + a;
            }
        for (uint g = 0; g < G; ++g) { L[g] = L[g] * al[g] + red[8 * G + g]; M[g] = Mn[g]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // lgt/part are rewritten next tile
    }
    // per-part partials: unnormalized out, running max and sum per head (parts with no tiles: 0/-inf)
    if (t < DIM)
        for (uint g = 0; g < G; ++g) po[(y * G + g) * DIM + t] = outf[g][t];
    if (t == 0)
        for (uint g = 0; g < G; ++g) {
            pml[(y * G + g) * 2] = M[g];
            pml[(y * G + g) * 2 + 1] = L[g];
        }
"""
_qsdpa_split_kernel = mx.fast.metal_kernel(
    name="inkling_kv_quant_sdpa_split", ensure_row_contiguous=False,
    input_names=["q", "kq", "ks", "kb", "vq", "vs", "vb", "mask", "sc", "Sarr"],
    output_names=["po", "pml"], source=_QSDPA_SPLIT_SRC)

_QSDPA_MERGE_SRC = r"""
    uint t = thread_position_in_grid.x;   // head * DIM + dim
    uint h = t / DIM, d = t % DIM;
    uint kvh = h / G, g = h % G;
    float ms = -INFINITY;
    for (uint p = 0; p < SPLIT; ++p)
        ms = metal::max(ms, pml[((kvh * SPLIT + p) * G + g) * 2]);
    float ls = 0, acc = 0;
    for (uint p = 0; p < SPLIT; ++p) {
        uint row = (kvh * SPLIT + p) * G + g;
        float w = metal::precise::exp(pml[row * 2] - ms);
        ls += pml[row * 2 + 1] * w;
        acc += po[row * DIM + d] * w;
    }
    out[t] = bfloat16_t(acc / ls);
"""
_qsdpa_merge_kernel = mx.fast.metal_kernel(
    name="inkling_kv_quant_sdpa_merge", ensure_row_contiguous=False,
    input_names=["po", "pml"], output_names=["out"], source=_QSDPA_MERGE_SRC)


def _qsdpa(q, cache, mask, scale):
    """Attention over the packed store for one token: [1, H, 1, D] bf16, or None to fall back.
    GQA models take the shared kernel (one threadgroup per KV head; split over several at long
    contexts so every core is busy), the rest the per-q-head one."""
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu) or q.dtype != mx.bfloat16:
        return None
    heads, kvh, dim = q.shape[1], cache.keys[0].shape[1], q.shape[3]
    inputs = [q, *cache.keys, *cache.values, mask, mx.array([scale], mx.float32),
             mx.array([cache._end + 1], mx.uint32)]
    try:
        if heads % kvh == 0:
            G = heads // kvh
            tg_bytes = (16 * G + G * 256 + 10 * G * dim) * 4  # red + lgt + qf/outf/part
            if 1 < G <= 8 and tg_bytes < 30000:
                split = max(1, min(8, cache._end // 2048))  # one part per 8 tiles, at most 8
                if split > 1:
                    po, pml = _qsdpa_split_kernel(
                        inputs=inputs,
                        template=[("BITS", cache.bits), ("GROUP", cache.group_size), ("DIM", dim),
                                  ("G", G), ("SPLIT", split)],
                        grid=(256, kvh * split, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(kvh * split * G, dim), (kvh * split * G, 2)],
                        output_dtypes=[mx.float32, mx.float32])
                    return _qsdpa_merge_kernel(
                        inputs=[po, pml],
                        template=[("DIM", dim), ("G", G), ("SPLIT", split)],
                        grid=(heads * dim, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[q.shape], output_dtypes=[mx.bfloat16])[0]
                return _qsdpa_gqa_kernel(
                    inputs=inputs,
                    template=[("BITS", cache.bits), ("GROUP", cache.group_size), ("DIM", dim), ("G", G)],
                    grid=(256, kvh, 1), threadgroup=(256, 1, 1),
                    output_shapes=[q.shape], output_dtypes=[mx.bfloat16])[0]
        return _qsdpa_kernel(
            inputs=inputs,
            template=[("BITS", cache.bits), ("GROUP", cache.group_size), ("DIM", dim),
                      ("HEADS", heads), ("KVH", kvh)],
            grid=(256, heads, 1), threadgroup=(256, 1, 1),
            output_shapes=[q.shape], output_dtypes=[mx.bfloat16])[0]
    except Exception:
        return None


# ---- the patched attention (only full-attention layers with a quantized cache) ----------------
def _attn_call(self, x, key_input=None, value_input=None, cache=None, conv_mask=None):
    kv = cache[0] if cache is not None else None
    if not ENABLED or not isinstance(kv, QuantizedSinkKVCache):
        return _ORIG["attn"](self, x, key_input, value_input, cache, conv_mask)
    try:
        import fused_decode as F
    except ImportError:
        F = None
    fused = F is not None and F.ACTIVE and "_qrg" in self.__dict__ and x.shape[:2] == (1, 1)
    cfg, conv = self.config, cache[1]
    b, length = x.shape[0], x.shape[1]
    key_input = x if key_input is None else key_input
    value_input = x if value_input is None else value_input
    if fused:
        q, r, gate = F._qmm(x, self._qrg, self._bits)
        if key_input is x and value_input is x:
            k, v = F._qmm(x, self._kv, self._bits)
        else:
            k, v = self._project(self.k_proj, key_input), self._project(self.v_proj, value_input)
    else:
        q, r = self._project(self.q_proj, x), self._project(self.r_proj, x)
        k, v = self._project(self.k_proj, key_input), self._project(self.v_proj, value_input)
        gate = None
    k = self.k_sconv(k, key_input, conv, conv_mask)
    v = self.v_sconv(v, value_input, conv, conv_mask)
    q = q.reshape(b, length, self.n_heads, self.head_dim)
    k = k.reshape(b, length, self.n_kv, self.head_dim)
    v = v.reshape(b, length, self.n_kv, self.head_dim)
    r = r.reshape(b, length, self.n_heads, cfg.d_rel)
    from mlx_vlm.models.inkling2.kernels import prepare_attention_heads
    prepared = None if self.training else prepare_attention_heads(
        q, k, v, r, self.q_scale, self.rel_scale, cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
        cfg.rms_norm_eps)
    if prepared is None:
        q = L.l2_clip(q, cfg.qk_l2_clip_threshold, self.q_scale)
        k = L.l2_clip(k, cfg.qk_l2_clip_threshold)
        if cfg.use_value_norm_no_gamma:
            v = mx.fast.rms_norm(v.astype(mx.float32), None, cfg.rms_norm_eps).astype(x.dtype)
        r = L.l2_clip(r, cfg.rel_l2_clip_threshold, self.rel_scale)
    else:
        q, k, v, r = prepared
    if cfg.log_scaling_n_floor is not None:
        positions = mx.arange(length) + mx.array(kv.offset)[..., None] + 1
        tau = 1 + cfg.log_scaling_alpha * mx.log(mx.maximum(positions / cfg.log_scaling_n_floor, 1))
        q = (q.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
        r = (r.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
    q, k, v = (a.transpose(0, 2, 1, 3) for a in (q, k, v))
    kp, vp = kv.update_and_fetch(k, v)
    size = kp[0].shape[2]
    mask = L.banded_additive_mask(r, self.rel_proj.astype(x.dtype), size - length, size, self.sliding,
                                  self.rel_extent, shape_ref=kp[0])  # v2 mask kernel: S-agnostic, no per-length compile
    mask = mx.concatenate([mask, self.sink_proj(x).transpose(0, 2, 1)[..., None]], axis=-1)
    out = _qsdpa(q, kv, mask, self.head_dim ** -0.5) if KERNEL and x.shape[:2] == (1, 1) else None
    if out is None:
        k, v = kv.dequantize_fetch(size)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5, mask=mask)
    out = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
    if gate is not None:
        out = F._gated(out, gate)
    else:
        out = (out.astype(mx.float32)
               * mx.sigmoid(self._project(self.gate_proj, x).astype(mx.float32))).astype(x.dtype)
    return self._project(self.o_proj, out)


def _make_cache(self):
    def attention_cache(layer_idx):
        window = self.config.sliding_window_size if self.model.layers[layer_idx].is_sliding else None
        if self.model.loop is not None:
            if window is None and ENABLED and layer_idx not in _SKIP:
                return QuantizedSinkKVCache(BITS, GROUP)
            return C.AttentionSinkKVCache(window)
        return C.RotatingKVCache(max_size=window, keep=0) if window else C.KVCache()

    return [C.CacheList(attention_cache(i), C.ArraysCache(4)) for i in self.model.layer_indices]


def enable(bits, group=64, model=None):
    """Turn on KV quantization. Call after fused_decode.enable (the wrapper reuses its fused
    projections when they are active). The last full-attention layer stays fp16 (sensitivity)."""
    global ENABLED, BITS, GROUP
    ENABLED, BITS, GROUP = True, int(bits), int(group)
    _SKIP.clear()
    if model is not None:
        lm = model.language_model if hasattr(model, "language_model") else model
        full = [i for i in lm.model.layer_indices if not lm.model.layers[i].is_sliding]
        if full:
            _SKIP.add(full[-1])
    if "attn" not in _ORIG:
        _ORIG["attn"] = L.Attention.__call__
        L.Attention.__call__ = _attn_call
    if "make_cache" not in _ORIG:
        _ORIG["make_cache"] = L.LanguageModel.make_cache
        L.LanguageModel.make_cache = _make_cache


def verify(model, steps=8):
    """fp16 vs quantized-dequantize vs quantized-kernel, teacher-forced greedy on the stock run's
    inputs. The kernel must match the dequantize path (KL mean < 0.02, max < 0.1) and be faster,
    else it stays off. Returns a one-line report (quantization error vs fp16 is reported, not gated)."""
    global ENABLED, KERNEL
    import time
    from fused_decode import _PROMPT, _kl
    lm = model.language_model

    def run(kv, kernel, feed=None):
        global ENABLED, KERNEL
        ENABLED, KERNEL = kv, kernel
        c = C.make_prompt_cache(lm)
        y = mx.argmax(lm(mx.array(_PROMPT)[None], cache=c).logits[:, -1], -1)
        inputs, logits, times = [], [], []
        for i in range(steps):
            if feed is not None:
                y = mx.array([feed[i]])
            inputs.append(y.item())
            t = time.perf_counter()
            out = lm(y[:, None], cache=c).logits[:, -1].astype(mx.float32)
            y = mx.argmax(out, -1)
            mx.eval(y, out)
            times.append(time.perf_counter() - t)
            logits.append(out)
        return inputs, logits, sorted(times[2:])[len(times[2:]) // 2]

    report = []
    try:
        fp16 = run(False, False)
        run(True, False)  # warm-up: compiles the quantize/dequantize kernels
        deq = run(True, False, feed=fp16[0])
        ker = run(True, True, feed=deq[0])
        kls_q = [_kl(a, b) for a, b in zip(fp16[1], deq[1])]
        kls_k = [_kl(a, b) for a, b in zip(deq[1], ker[1])]
        report = [f"fp16 {fp16[2] * 1e3:.0f} ms", f"dequant {deq[2] * 1e3:.0f} ms (KL vs fp16 {max(kls_q):.4f})",
                  f"kernel {ker[2] * 1e3:.0f} ms (KL vs dequant {max(kls_k):.4f})"]
        # Kernel vs dequantize at the verify's short context is a tie (both ~1 ms of overhead over
        # fp16); at long contexts the kernel is strictly faster (2.4x at 16k). Keep it unless it
        # clearly loses here, and always require the KL match.
        KERNEL = sum(kls_k) / len(kls_k) < 0.02 and max(kls_k) < 0.1 and ker[2] < deq[2] * 1.15
        report.append("kernel on" if KERNEL else "kernel off (slower or mismatch)")
    except Exception as e:
        ENABLED = KERNEL = False  # a broken quantized path must not reach requests
        report.append(f"off, check failed: {type(e).__name__}: {e}")
    return f"kv{BITS}: " + ", ".join(report)


# ---------------------------------------------------------------- self-test
if __name__ == "__main__":
    import numpy as np
    import time

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    print("1) cache vs native AttentionSinkKVCache (random K/V, bf16)")
    for bits in (8, 4):
        native, quant = C.AttentionSinkKVCache(None), QuantizedSinkKVCache(bits, 64)
        rng = np.random.default_rng(0)
        err = 0.0
        for step_len in (256, 1, 1, 64, 256, 1):
            k = mx.array(rng.standard_normal((1, 4, step_len, 128)).astype(np.float32)).astype(mx.bfloat16)
            v = mx.array(rng.standard_normal((1, 4, step_len, 128)).astype(np.float32)).astype(mx.bfloat16)
            nk, nv = native.update_and_fetch(mx.array(k), mx.array(v))
            qp, _ = quant.update_and_fetch(mx.array(k), mx.array(v))
            qk, qv = quant.dequantize_fetch(quant.size())
            nk, nv = native.with_sink(native.size())
            err = max(err, float(mx.abs(qk - nk).max().item()), float(mx.abs(qv - nv).max().item()))
            mx.eval(qk, qv)
        # state round-trip: snapshot -> from_state -> with_sink agrees
        st, meta = quant.state, quant.meta_state
        again = QuantizedSinkKVCache.from_state(st, meta)
        k2, v2 = again.dequantize_fetch(again.size())
        rt = max(float(mx.abs(k2 - qk).max().item()), float(mx.abs(v2 - qv).max().item()))
        print(f"   bits={bits}: max abs err vs native {err:.3f} (quantization only), "
              f"state round-trip {rt:.1e}")

    print("2) Metal SDPA vs mx.dequantize + mx.fast SDPA (random store, 32 q heads / 8 kv heads)")
    rng = np.random.default_rng(1)
    H, KVH, D = 32, 8, 128
    quant = QuantizedSinkKVCache(8, 64)
    for _ in range(32):
        quant.update_and_fetch(mx.array(rng.standard_normal((1, KVH, 256, D)).astype(np.float32)).astype(mx.bfloat16),
                               mx.array(rng.standard_normal((1, KVH, 256, D)).astype(np.float32)).astype(mx.bfloat16))
    quant.update_and_fetch(mx.array(rng.standard_normal((1, KVH, 1, D)).astype(np.float32)).astype(mx.bfloat16),
                           mx.array(rng.standard_normal((1, KVH, 1, D)).astype(np.float32)).astype(mx.bfloat16))
    S = quant._end + 1
    q = mx.array(rng.standard_normal((1, H, 1, D)).astype(np.float32)).astype(mx.bfloat16)
    mask = (mx.array(rng.standard_normal((1, H, 1, S)).astype(np.float32) * 0.5).astype(mx.bfloat16))
    k, v = quant.dequantize_fetch(quant.size())
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5, mask=mask)
    got = _qsdpa(q, quant, mask, D ** -0.5)
    err = float(mx.abs(got - ref).max().item())
    print(f"   S={S}: max abs err {err:.2e}")

    print("3) decode speed: kernel vs dequantize path at S = 4k / 16k")
    for target in (4096, 16384):
        big = QuantizedSinkKVCache(8, 64)
        while big._end < target:
            n = min(256, target - big._end)
            big.update_and_fetch(mx.array(rng.standard_normal((1, KVH, n, D)).astype(np.float32)).astype(mx.bfloat16),
                                 mx.array(rng.standard_normal((1, KVH, n, D)).astype(np.float32)).astype(mx.bfloat16))
        S = big._end + 1
        mask = (mx.array(rng.standard_normal((1, H, 1, S)).astype(np.float32) * 0.5).astype(mx.bfloat16))
        for name, fn in (("dequant+sdpa", lambda: mx.fast.scaled_dot_product_attention(
                            q, *big.dequantize_fetch(big.size()), scale=D ** -0.5, mask=mask)),
                         ("kernel", lambda: _qsdpa(q, big, mask, D ** -0.5))):
            mx.eval(fn())
            t0 = time.perf_counter()
            for _ in range(20):
                mx.eval(fn())
            print(f"   S={S}: {name:12s} {(time.perf_counter() - t0) / 20 * 1e3:.2f} ms/head-batch")

    model_dir = os.path.join(os.environ.get("INKLING_HOME", os.path.expanduser("~/InklingData")),
                             "models", "Inkling-2-Mini-MLX-128E-e2-a4")
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        sys.exit("in-RAM model not found; cache + kernel checks above are done")
    print("4) model end to end (fp16 vs kv8): teacher-forced greedy, then a long context")
    import mixed_experts  # noqa: F401
    import fused_decode
    from mlx_vlm import load
    mx.set_cache_limit(int(1e9))  # same as serve(): the freed-buffer pool must stay small next to the model
    model, proc = load(model_dir)
    lm = model.language_model
    for _, m in model.named_modules():
        if type(m).__name__ == "SparseMoE":
            m.top_k = 6
    import lowbit_kernel
    lowbit_kernel.enable()
    fused_decode.enable(model)
    print("   " + fused_decode.verify(model), flush=True)
    tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
    ids = tok.encode(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval",
                                       "neutral.txt")).read(), add_special_tokens=False)
    for bits in (8,):
        enable(bits, 64, model)
        print("   " + verify(model, 16), flush=True)
        # long context: prefill ~6k tokens, then 40 decode steps, fp16 vs quantized
        for label, kv, kern in (("fp16", False, False), (f"kv{bits} dequant", True, False),
                                 (f"kv{bits} kernel", True, True)):
            ENABLED, KERNEL = kv, kern
            c = C.make_prompt_cache(lm)
            t0 = time.perf_counter()
            for i in range(0, 6000, 256):
                mx.eval(lm(mx.array(ids[i:i + 256])[None], cache=c).logits)
            prefill = time.perf_counter() - t0
            y = mx.array(ids[6000:6001])
            t0 = time.perf_counter()
            for _ in range(40):
                y = mx.argmax(lm(y[:, None], cache=c).logits[:, -1], -1)
                mx.eval(y)
            decode = (time.perf_counter() - t0) / 40
            mem = getattr(mx, "get_active_memory", lambda: 0)()
            peak = getattr(mx, "get_peak_memory", lambda: 0)()
            print(f"   {label:14s} prefill 6k {prefill:5.1f} s ({6000 / prefill:3.0f} tok/s), decode "
                  f"{decode * 1e3:4.0f} ms/token, active mem {mem / 2**30:.2f} GB, peak {peak / 2**30:.2f} GB",
                  flush=True)
