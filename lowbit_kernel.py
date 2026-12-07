"""Gathered low-bit matrix-vector products for single-token MoE decode, as custom Metal kernels.

    gather_qmv:  y[k, n] = sum_d  W[idx[k], n, d] * x[k or 0, d]      W affine-quantized like mx.quantize (group 64)

MLX's gather_qmm takes about as long at 2-bit as at 4-bit on an M1 (bound by per-weight unpacking, ~28 GB/s at
2-bit). These kernels keep x and its per-group sums in threadgroup memory, read each 64-weight group as one 16-byte
(2-bit) vector, unpack 4 codes per mask, and fetch the next group's weights/scales/biases while computing the
current one.
Unpack scheme (2026-12-03): the word is shifted per sub-byte position and x is stored byte-interleaved in
threadgroup memory, so each (word, position) needs one aligned float4 read and no multiply — the previous kernel
re-scaled x per word (16 muls/word at 2-bit) to fold the 2^(BITS*m) weight factor into x instead. Same
isolated throughput (~20 ms/token, 36 GB/s), but 5-7 % faster end to end (bench/genbench quick set, same day:
18.5 vs 17.2 tok/s) — inside the real decode graph the lower ALU per kernel overlaps better with other work.
Also measured the same day: a simdgroup_matrix (matrix-unit) variant is not viable on the M1 — with a
serial-dependency loop and a correct launch, mma runs at 0.81 TFLOPS vs 1.62 for plain FMA
(bench/mma_smoke2.py), i.e. emulated on the same FMA pipeline with no hardware advantage. And a chunked
load restructure (contiguous 64-B group spans, vectorized scales, 4x deeper prefetch — see
gather_qmv_chunked) loses to register pressure in every regime: the per-group 16-B loads are glued by L2
well enough that wider loads don't pay on this GPU (bench/mem_probe.py for the bandwidth breakdown).
Instrumentation note: mx.fast.metal_kernel's grid is THREADS per dimension, not threadgroups — a probe
kernel that passes threadgroup counts as grid launches 1/N of the threads, reads almost nothing, and
appears 10x faster than physics. MLX's lazy graph also CSE-deduplicates identical repeated launches, so
self-check loops with fixed inputs measure warm-cache reuse, not streaming.
Run this file for a correctness check against mx.gather_qmm and a speed comparison.
"""
import mlx.core as mx

_BODY = """
    // one threadgroup = TG_ROWS rows of one expert route k; LPR lanes share a row; M matrices could share x
    constexpr uint G = IN / 64;              // quantization groups per row
    constexpr uint WPG = 64 * BITS / 32;     // uint32 words per group
    constexpr uint WV = WPG / 4;             // uint4 vectors per group
    constexpr uint VPW = 32 / BITS;         // values per uint32 word
    constexpr uint SUB = 8 / BITS;           // values per byte
    constexpr uint WSPAN = 4 * SUB;          // x floats per word's block (16 at 2-bit, 8 at 4-bit)
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr uint BYTE_MASK = (0x01010101u * MASK);
    constexpr uint RPS = 32 / LPR;           // rows per simdgroup
    constexpr uint M = %(M)d;                // matrices sharing x (2 = gate and up)
    constexpr uint Q = M * R;                // row streams per lane
    // byte-interleaved x: the dot for word c, sub-position m pairs byte b (which holds value b*SUB+m)
    // with xq[m].float4[b], so the value at in-group index c*VPW + b*SUB + m lives at c*WSPAN + b + 4*m.
    // One aligned threadgroup float4 read per (word, m) then; the old kernel instead rebuilt and
    // re-scaled x per word (16 muls) to fold the 2^(BITS*m) weight factor into x. Shifting the word
    // instead of scaling x keeps the fp32 dots bit-identical and cuts most of the unpack ALU.
    threadgroup float X4[IN];
    threadgroup float gsum[G];
    uint k = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    const device bfloat16_t* xk = x + (XPK ? k * IN : 0);
    for (uint i = tid; i < IN; i += TG_THREADS) {
        uint r = i %% 64, c = r / VPW, rem = r %% VPW, bb = rem / SUB, m = rem %% SUB;
        X4[i - r + c * WSPAN + bb + 4 * m] = float(xk[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = simdgroup_index_in_threadgroup; g < G; g += TG_THREADS / 32) {
        float s = simd_sum(X4[g * 64 + thread_index_in_simdgroup] + X4[g * 64 + 32 + thread_index_in_simdgroup]);
        if (thread_index_in_simdgroup == 0) gsum[g] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lane = thread_index_in_simdgroup, sub = lane %% LPR;
    uint rbase = threadgroup_position_in_grid.x * TG_ROWS + simdgroup_index_in_threadgroup * (RPS * R) + (lane / LPR) * R;
    ulong e = idx[k];
    const device uint4* wrow[Q];
    const device bfloat16_t* srow[Q];
    const device bfloat16_t* brow[Q];
    for (uint m = 0; m < M; m++)
        for (uint r = 0; r < R; r++) {
            ulong row = e * N + min(rbase + r, uint(N - 1));
            wrow[m * R + r] = (const device uint4*)(%(W)s + row * (G * WPG));
            srow[m * R + r] = %(S)s + row * G;
            brow[m * R + r] = %(B)s + row * G;
        }
    float acc[Q];
    uint4 vn[Q][WV];
    float sn[Q], bn[Q];
    for (uint q = 0; q < Q; q++) {
        acc[q] = 0;
        if (sub < G) {
            for (uint h = 0; h < WV; h++) vn[q][h] = wrow[q][sub * WV + h];
            sn[q] = float(srow[q][sub]); bn[q] = float(brow[q][sub]);
        }
    }
    for (uint g = sub; g < G; g += LPR) {
        const threadgroup float* xg = X4 + g * 64;
        uint4 v[Q][WV];
        float sc[Q], bi[Q];
        for (uint q = 0; q < Q; q++) {
            for (uint h = 0; h < WV; h++) v[q][h] = vn[q][h];
            sc[q] = sn[q]; bi[q] = bn[q];
        }
        if (g + LPR < G)                     // fetch the next group while this one computes
            for (uint q = 0; q < Q; q++) {
                for (uint h = 0; h < WV; h++) vn[q][h] = wrow[q][(g + LPR) * WV + h];
                sn[q] = float(srow[q][g + LPR]); bn[q] = float(brow[q][g + LPR]);
            }
        float dot[Q];
        for (uint q = 0; q < Q; q++) dot[q] = 0;
        // bytewise unpack, no x re-scaling: byte b of (word >> BITS*m) & BYTE_MASK is code_{b*SUB+m};
        // xq[m] is the matching x float4, read as one aligned vector from the interleaved layout
        for (uint c = 0; c < WPG; c++) {
            float4 xq[SUB];
            for (uint m = 0; m < SUB; m++)
                xq[m] = *(const threadgroup float4*)(xg + c * WSPAN + m * 4);
            for (uint q = 0; q < Q; q++) {
                uint word = v[q][c / 4][c %% 4];
                for (uint m = 0; m < SUB; m++)
                    dot[q] += metal::dot(float4(as_type<uchar4>((word >> (BITS * m)) & BYTE_MASK)), xq[m]);
            }
        }
        for (uint q = 0; q < Q; q++) acc[q] += sc[q] * dot[q] + bi[q] * gsum[g];
    }
    for (uint q = 0; q < Q; q++)
        for (uint off = LPR / 2; off > 0; off /= 2) acc[q] += simd_shuffle_down(acc[q], off);
    for (uint r = 0; r < R; r++)
        if (sub == 0 && rbase + r < N) {
            %(OUT)s
        }
"""
_PLAIN = dict(M=1, W="w", S="scales", B="biases", OUT="y[k * N + rbase + r] = bfloat16_t(acc[r]);")
_kernel = mx.fast.metal_kernel(name="gather_qmv_lowbit", input_names=["x", "w", "scales", "biases", "idx"],
                                output_names=["y"], source=_BODY % _PLAIN)

# Chunked restructure (2026-12-04) — MEASURED SLOWER for this model's 2-bit experts, kept as a documented
# dead end: each lane takes CPG whole groups per step (one contiguous 32-64 B weight span, vectorized
# scale/bias loads, CPG*LPR groups of prefetch). The diagnosis behind it (bench/mem_probe.py, all-unique
# 85 MB: contiguous 47.6, the per-group access pattern 38.5, + compute 33.3 GB/s) was right that the load
# pattern costs bandwidth, but at 2 bits the extra registers cost more: model regime (48 visits x varying
# 6-expert sets) per-group lpr2 44.0 GB/s vs chunked lpr2 34.6, lpr4 31.0. The M1's per-group 16-B loads
# are glued by L2 well enough that wider loads don't pay. (At 4 bits, with CPG=2 and the same register
# budget, the chunked kernel is the faster one in the warm self-check loop — noted for other models.)
_BODY2 = """
    constexpr uint G = IN / 64;              // quantization groups per row
    constexpr uint CPG = %(CPG)d;            // groups per chunk (compile-time: 4 or 2)
    constexpr uint WPG = 64 * BITS / 32;     // uint32 words per group
    constexpr uint WPU = WPG / 4;            // uint4 vectors per group
    constexpr uint NCH = G / CPG;            // chunks per row
    constexpr uint VPW = 32 / BITS;          // values per uint32 word
    constexpr uint SUB = 8 / BITS;           // values per byte
    constexpr uint WSPAN = 4 * SUB;          // x floats per word's block
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr uint BYTE_MASK = (0x01010101u * MASK);
    constexpr uint RPS = 32 / LPR;           // rows per simdgroup
    constexpr uint M = %(M)d;                // matrices sharing x
    constexpr uint Q = M * R;                // row streams per lane
    threadgroup float X4[IN];               // byte-interleaved x, as in _BODY
    threadgroup float gsum[G];
    uint k = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    const device bfloat16_t* xk = x + (XPK ? k * IN : 0);
    for (uint i = tid; i < IN; i += TG_THREADS) {
        uint r = i %% 64, c = r / VPW, rem = r %% VPW, bb = rem / SUB, m = rem %% SUB;
        X4[i - r + c * WSPAN + bb + 4 * m] = float(xk[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = simdgroup_index_in_threadgroup; g < G; g += TG_THREADS / 32) {
        float s = simd_sum(X4[g * 64 + thread_index_in_simdgroup] + X4[g * 64 + 32 + thread_index_in_simdgroup]);
        if (thread_index_in_simdgroup == 0) gsum[g] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lane = thread_index_in_simdgroup, sub = lane %% LPR;
    uint rbase = threadgroup_position_in_grid.x * TG_ROWS + simdgroup_index_in_threadgroup * (RPS * R) + (lane / LPR) * R;
    ulong e = idx[k];
    const device uint4* wrow[Q];
    const device bfloat16_t* srow[Q];
    const device bfloat16_t* brow[Q];
    for (uint m = 0; m < M; m++)
        for (uint r = 0; r < R; r++) {
            ulong row = e * N + min(rbase + r, uint(N - 1));
            wrow[m * R + r] = (const device uint4*)(%(W)s + row * (G * WPG));
            srow[m * R + r] = %(S)s + row * G;
            brow[m * R + r] = %(B)s + row * G;
        }
    float acc[Q];
    uint4 vc[Q][CPG][WPU];
    uint4 vn[Q][CPG][WPU];
    float sc[Q][CPG], bi[Q][CPG], sn[Q][CPG], bn[Q][CPG];
    for (uint q = 0; q < Q; q++) {
        acc[q] = 0;
        if (sub < NCH) {
            for (uint gi = 0; gi < CPG; gi++)
                for (uint u = 0; u < WPU; u++) vn[q][gi][u] = wrow[q][sub * CPG * WPU + gi * WPU + u];
            %(SBLOAD)s
        }
    }
    for (uint c = sub; c < NCH; c += LPR) {
        for (uint q = 0; q < Q; q++) {
            for (uint gi = 0; gi < CPG; gi++)
                for (uint u = 0; u < WPU; u++) vc[q][gi][u] = vn[q][gi][u];
            for (uint gi = 0; gi < CPG; gi++) { sc[q][gi] = sn[q][gi]; bi[q][gi] = bn[q][gi]; }
            if (c + LPR < NCH) {
                uint off = (c + LPR) * CPG;
                for (uint gi = 0; gi < CPG; gi++)
                    for (uint u = 0; u < WPU; u++) vn[q][gi][u] = wrow[q][off * WPU + gi * WPU + u];
                %(SBLOAD2)s
            }
        }
        for (uint gi = 0; gi < CPG; gi++) {
            uint g = c * CPG + gi;
            const threadgroup float* xg = X4 + g * 64;
            float dot[Q];
            for (uint q = 0; q < Q; q++) dot[q] = 0;
            for (uint w = 0; w < WPG; w++) {
                float4 xq[SUB];
                for (uint m = 0; m < SUB; m++)
                    xq[m] = *(const threadgroup float4*)(xg + w * WSPAN + m * 4);
                for (uint q = 0; q < Q; q++) {
                    uint word = vc[q][gi][w / 4][w %% 4];
                    for (uint m = 0; m < SUB; m++)
                        dot[q] += metal::dot(float4(as_type<uchar4>((word >> (BITS * m)) & BYTE_MASK)), xq[m]);
                }
            }
            for (uint q = 0; q < Q; q++) acc[q] += sc[q][gi] * dot[q] + bi[q][gi] * gsum[g];
        }
    }
    for (uint q = 0; q < Q; q++)
        for (uint off = LPR / 2; off > 0; off /= 2) acc[q] += simd_shuffle_down(acc[q], off);
    for (uint r = 0; r < R; r++)
        if (sub == 0 && rbase + r < N) {
            %(OUT)s
        }
"""
_SB = """
            if (CPG == 4) {           // the chunk's scales/biases: one 8-B load each, unpacked
                uint2 sv = *(const device uint2*)(srow[q] + OFF);
                uint2 bv = *(const device uint2*)(brow[q] + OFF);
                sn[q][0] = float(as_type<bfloat16_t>((ushort)(sv.x & 0xffffu)));
                sn[q][1] = float(as_type<bfloat16_t>((ushort)(sv.x >> 16)));
                sn[q][2] = float(as_type<bfloat16_t>((ushort)(sv.y & 0xffffu)));
                sn[q][3] = float(as_type<bfloat16_t>((ushort)(sv.y >> 16)));
                bn[q][0] = float(as_type<bfloat16_t>((ushort)(bv.x & 0xffffu)));
                bn[q][1] = float(as_type<bfloat16_t>((ushort)(bv.x >> 16)));
                bn[q][2] = float(as_type<bfloat16_t>((ushort)(bv.y & 0xffffu)));
                bn[q][3] = float(as_type<bfloat16_t>((ushort)(bv.y >> 16)));
            } else {
                uint sv = *(const device uint*)(srow[q] + OFF);      // CPG == 2
                uint bv = *(const device uint*)(brow[q] + OFF);
                sn[q][0] = float(as_type<bfloat16_t>((ushort)(sv & 0xffffu)));
                sn[q][1] = float(as_type<bfloat16_t>((ushort)(sv >> 16)));
                bn[q][0] = float(as_type<bfloat16_t>((ushort)(bv & 0xffffu)));
                bn[q][1] = float(as_type<bfloat16_t>((ushort)(bv >> 16)));
            }
"""
_PLAIN2 = dict(_PLAIN, CPG=4)
_PLAIN2["SBLOAD"] = _SB.replace("OFF", "sub * CPG")
_PLAIN2["SBLOAD2"] = _SB.replace("OFF", "(c + LPR) * CPG")
_kernel2 = {}  # CPG (4 or 2, baked into the source) -> compiled kernel
for _c in (4, 2):
    _p = dict(_PLAIN, CPG=_c)
    _p["SBLOAD"] = _SB.replace("OFF", "sub * CPG")
    _p["SBLOAD2"] = _SB.replace("OFF", "(c + LPR) * CPG")
    _kernel2[_c] = mx.fast.metal_kernel(name=f"gather_qmv_lowbit_chunked_c{_c}",
                                        input_names=["x", "w", "scales", "biases", "idx"],
                                        output_names=["y"], source=_BODY2 % _p)
ACTIVE = True  # False: SwitchGLU runs the stock code (fused_decode.verify sets it per Mac)
TG_THREADS, ROWS_PER_LANE = 256, 1  # best of a sweep on M1 (lanes/row 4; see _launch for the lpr2 A/B)


def _launch(kern, x, mats, idx, extra, bits, lanes_per_row, rows_per_lane, tg_threads):
    w, scales = mats[0], mats[1]
    n, in_dim = w.shape[-2], scales.shape[-1] * 64
    k = idx.size
    groups = in_dim // 64
    lpr = lanes_per_row or next(l for l in (4, 2, 8, 1, 16, 32) if groups % l == 0)  # 4: lpr2 is ~5 % faster
    # for the expert slice in isolation (44.0 vs 42.0 GB/s, 48 visits x varying expert sets, 2026-12-04)
    # but ~1 % slower end to end (genbench quick A/B, same hour: 17.77 vs 17.59 tok/s) — fewer
    # threadgroups per launch lose more to the rest of the decode graph than the loads gain.
    r, tgt = rows_per_lane or ROWS_PER_LANE, tg_threads or TG_THREADS
    tg_rows = tgt // 32 * (32 // lpr) * r
    return kern(inputs=[x.reshape(-1), *mats, idx.reshape(-1).astype(mx.uint32), *extra],
                template=[("IN", in_dim), ("N", n), ("BITS", bits), ("LPR", lpr), ("TG_ROWS", tg_rows),
                          ("TG_THREADS", tgt), ("R", r), ("XPK", int(x.size == k * in_dim and k > 1))],
                grid=((n + tg_rows - 1) // tg_rows * tgt, k, 1), threadgroup=(tgt, 1, 1),
                output_shapes=[(k, n)], output_dtypes=[mx.bfloat16])[0]


def gather_qmv(x, w, scales, biases, idx, bits=2, lanes_per_row=None, rows_per_lane=None, tg_threads=None):
    """x: [IN] or [K, IN] (bf16); w/scales/biases: one expert stack from mx.quantize (group 64); idx: [K] uint32.
    Returns [K, N] bf16."""
    return _launch(_kernel, x, (w, scales, biases), idx, (), bits, lanes_per_row, rows_per_lane, tg_threads)


def _cpg(groups, bits):
    cpg = 4 // max(1, (64 * bits // 32) // 4)      # keep a chunk at ~4 uint4s: 2-bit -> 4 groups, 4-bit -> 2
    if groups % cpg:
        cpg = 2 if groups % 2 == 0 else None
    return cpg


def gather_qmv_chunked(x, w, scales, biases, idx, bits=2, lanes_per_row=None, rows_per_lane=None, tg_threads=None):
    """Same contract as gather_qmv; each lane takes CPG whole groups per step (contiguous weight span,
    vectorized scale/bias loads, CPG*LPR groups of prefetch). Falls back to gather_qmv for odd group
    counts. Accumulation order differs from gather_qmv, so bf16 outputs can differ by one ulp."""
    n, in_dim = w.shape[-2], scales.shape[-1] * 64
    groups = in_dim // 64
    cpg = _cpg(groups, bits)
    if cpg is None:
        return gather_qmv(x, w, scales, biases, idx, bits, lanes_per_row, rows_per_lane, tg_threads)
    return _launch(_kernel2[cpg], x, (w, scales, biases), idx, (), bits,
                   lanes_per_row, rows_per_lane, tg_threads)


def _eligible(layer):
    return (getattr(layer, "mode", None) == "affine" and getattr(layer, "group_size", None) == 64
            and getattr(layer, "bits", None) in (2, 4) and getattr(layer, "biases", None) is not None and "bias" not in layer)


def enable():
    """Single-token decode of quantized SwitchGLU (gate, up, down) through these kernels; everything else unchanged.
    (Gate+up+activation as one kernel was tried: fewer dispatches but slower, 20.6 vs 18.9 ms per token.)"""
    from mlx_vlm.models.switch_layers import SwitchGLU
    original = SwitchGLU.__call__

    def call(self, x, indices, weights=None, shared=None, residual=None):
        g, u, d = self.gate_proj, self.up_proj, self.down_proj
        if (ACTIVE and weights is None and shared is None and residual is None and x.size == x.shape[-1]
                and all(_eligible(p) for p in (g, u, d))):
            idx = indices.reshape(-1)
            h = self.activation(gather_qmv(x, u.weight, u.scales, u.biases, idx, u.bits),
                                gather_qmv(x, g.weight, g.scales, g.biases, idx, g.bits))
            out = gather_qmv(h, d.weight, d.scales, d.biases, idx, d.bits)
            return out.reshape(*x.shape[:-1], idx.size, out.shape[-1]).astype(x.dtype)
        return original(self, x, indices, weights=weights, shared=shared, residual=residual)

    SwitchGLU.__call__ = call


if __name__ == "__main__":
    import time
    D, I, E, K = 2304, 1152, 128, 6
    for bits in (2, 4):
        W = {p: mx.quantize(mx.random.normal(s).astype(mx.bfloat16) * 0.02, group_size=64, bits=bits)
             for p, s in (("gate", (E, I, D)), ("up", (E, I, D)), ("down", (E, D, I)))}
        mx.eval(W)
        x = mx.random.normal((D,)).astype(mx.bfloat16) * 4
        idx = mx.array([3, 17, 64, 90, 101, 127], dtype=mx.uint32)
        gq = lambda v, w, i: mx.gather_qmm(v, *w, rhs_indices=i, transpose=True, group_size=64, bits=bits)
        ref, got = gq(x[None, None, None], W["gate"], idx[None]).reshape(K, I), gather_qmv(x, *W["gate"], idx, bits)
        xd = mx.random.normal((K, I)).astype(mx.bfloat16)
        ref_d, got_d = gq(xd[None, :, None], W["down"], idx[None]).reshape(K, D), gather_qmv(xd, *W["down"], idx, bits)
        for name, a, b in (("gate", ref, got), ("down", ref_d, got_d)):
            err = (mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max() / mx.abs(a.astype(mx.float32)).max()).item()
            assert err < 2e-2, (bits, name, err)
            print(f"{bits}-bit {name}: max rel err {err:.2e}")

        def token(mine, chunked=False):  # one decode token's expert matmuls: 48 layer visits x 3 for K experts
            fn = (lambda v, w, i: gather_qmv_chunked(v, *w, i, bits)) if chunked else \
                 (lambda v, w, i: gather_qmv(v, *w, i, bits)) if mine else \
                 (lambda v, w, i: mx.gather_qmm(v[None, None, None] if v.ndim == 1 else v.reshape(1, v.shape[-2], 1, v.shape[-1]),
                                               *w, rhs_indices=i[None], transpose=True, group_size=64, bits=bits).reshape(i.size, -1))
            outs = []
            for v in range(48):
                i = mx.random.randint(0, E, (K,)).astype(mx.uint32)
                h = fn(x, W["gate"], i) * fn(x, W["up"], i)
                outs.append(fn(h, W["down"], i))
            return outs
        gb = 48 * K * 3 * I * D * (bits + 0.5) / 8 / 1e9
        variants = [("gather_qmm", False, False), ("custom", True, False), ("chunked", True, True)]
        for name, mine, chunked in variants:
            mx.eval(token(mine, chunked)); t = time.perf_counter()
            for _ in range(5):
                mx.eval(token(mine, chunked))
            ms = (time.perf_counter() - t) / 5 * 1e3
            print(f"  {bits}-bit {name:10s}: {ms:5.1f} ms per token ({gb / ms * 1e3:.0f} GB/s)")
        # correctness of the chunked kernel against gather_qmm (gate + per-route down input)
        ref = gq(x[None, None, None], W["gate"], idx[None]).reshape(K, I)
        got = gather_qmv_chunked(x, *W["gate"], idx, bits)
        err = (mx.abs(ref.astype(mx.float32) - got.astype(mx.float32)).max() / mx.abs(ref.astype(mx.float32)).max()).item()
        assert err < 2e-2, (bits, "chunked gate", err)
        xd2 = mx.random.normal((K, I)).astype(mx.bfloat16)
        ref_d = gq(xd2[None, :, None], W["down"], idx[None]).reshape(K, D)
        got_d = gather_qmv_chunked(xd2, *W["down"], idx, bits)
        err_d = (mx.abs(ref_d.astype(mx.float32) - got_d.astype(mx.float32)).max() / mx.abs(ref_d.astype(mx.float32)).max()).item()
        assert err_d < 2e-2, (bits, "chunked down", err_d)
        print(f"  {bits}-bit chunked correctness: gate {err:.2e}, down {err_d:.2e}")
