"""Batch-1 quantized matrix-vector products (4-bit, group 64) for single-token attention decode.

    gemv:  y[n] = sum_d  W[n, d] * x[d]      W affine-quantized like mx.quantize

MLX's mx.quantized_matmul at the decode GEMV shapes leaves bandwidth on the table on an M1
(measured 2026-12-03, gemv_bench.py: q/r/gate 6528x2304 41.6 GB/s, fused k/v 2048x2304 24.8,
o_proj 2304x3072 34.8, of ~52 GB/s). This kernel uses the lowbit_kernel structure: x kept in
threadgroup memory in lowbit_kernel's byte-interleaved layout (one aligned float4 read per word,
no x re-scaling), lanes of a row split the quantization groups, and the next group's weights are
fetched while the current one computes. Run this file for a correctness check against
mx.quantized_matmul and a speed comparison on the model's decode shapes.
"""
import os

import mlx.core as mx

_BODY = """
    // one threadgroup = TG_ROWS rows; LPR lanes share a row and split its quantization groups
    constexpr uint G = IN / 64;              // quantization groups per row
    constexpr uint WPG = 64 * BITS / 32;     // uint32 words per group
    constexpr uint WV = WPG / 4;             // uint4 vectors per group
    constexpr uint VPW = 32 / BITS;          // values per uint32 word
    constexpr uint SUB = 8 / BITS;           // values per byte
    constexpr uint WSPAN = 4 * SUB;          // x floats per word's block
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr uint BYTE_MASK = (0x01010101u * MASK);
    constexpr uint RPS = 32 / LPR;           // rows per simdgroup
    // byte-interleaved x (see lowbit_kernel): value at in-group index c*VPW + b*SUB + m -> c*WSPAN + b + 4*m
    threadgroup float X4[IN];
    threadgroup float gsum[G];
    uint tid = thread_index_in_threadgroup;
    for (uint i = tid; i < IN; i += TG_THREADS) {
        uint r = i % 64, c = r / VPW, rem = r % VPW, bb = rem / SUB, m = rem % SUB;
        X4[i - r + c * WSPAN + bb + 4 * m] = float(x[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = simdgroup_index_in_threadgroup; g < G; g += TG_THREADS / 32) {
        float s = simd_sum(X4[g * 64 + thread_index_in_simdgroup] + X4[g * 64 + 32 + thread_index_in_simdgroup]);
        if (thread_index_in_simdgroup == 0) gsum[g] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lane = thread_index_in_simdgroup, sub = lane % LPR;
    uint rbase = threadgroup_position_in_grid.x * TG_ROWS + simdgroup_index_in_threadgroup * RPS + lane / LPR;
    const device uint4* wrow = (const device uint4*)(w + (ulong)min(rbase, uint(N - 1)) * (G * WPG));
    const device bfloat16_t* srow = scales + (ulong)min(rbase, uint(N - 1)) * G;
    const device bfloat16_t* brow = biases + (ulong)min(rbase, uint(N - 1)) * G;
    float acc = 0;
    uint4 vn[WV];
    float sn = 0, bn = 0;
    if (sub < G) {
        for (uint h = 0; h < WV; h++) vn[h] = wrow[sub * WV + h];
        sn = float(srow[sub]); bn = float(brow[sub]);
    }
    for (uint g = sub; g < G; g += LPR) {
        const threadgroup float* xg = X4 + g * 64;
        uint4 v[WV];
        float sc, bi;
        for (uint h = 0; h < WV; h++) v[h] = vn[h];
        sc = sn; bi = bn;
        if (g + LPR < G) {                    // fetch the next group while this one computes
            for (uint h = 0; h < WV; h++) vn[h] = wrow[(g + LPR) * WV + h];
            sn = float(srow[g + LPR]); bn = float(brow[g + LPR]);
        }
        float dot = 0;
        for (uint c = 0; c < WPG; c++) {
            float4 xq[SUB];
            for (uint m = 0; m < SUB; m++)
                xq[m] = *(const threadgroup float4*)(xg + c * WSPAN + m * 4);
            uint word = v[c / 4][c % 4];
            for (uint m = 0; m < SUB; m++)
                dot += metal::dot(float4(as_type<uchar4>((word >> (BITS * m)) & BYTE_MASK)), xq[m]);
        }
        acc += sc * dot + bi * gsum[g];
    }
    for (uint off = LPR / 2; off > 0; off /= 2) acc += simd_shuffle_down(acc, off);
    if (sub == 0 && rbase < N)
        y[rbase] = T(acc);
"""
_kernel = mx.fast.metal_kernel(name="gemv_quant_lowbit", input_names=["x", "w", "scales", "biases"],
                               output_names=["y"], source=_BODY)
ACTIVE = True  # False: the patched calls run the stock code (set by fused_decode.verify)
TG_THREADS = 256
# Which decode projections run through this kernel: "1" all, "qrg" only the wide q/r/gate fusion,
# "0" none (default). Isolated micro-benchmarks beat mx.quantized_matmul on every shape
# (2026-12-03: q/r/gate 46.5 vs 37.6 GB/s, o_proj 45.1 vs 38.8, fused k/v 39.5 vs 37.8), but in the
# real decode graph it is slower at every granularity (bench/genbench quick set, same day:
# stock 18.5 tok/s, qrg-only 18.1, all three 17.1) — back-to-back identical calls keep the weights
# L2-hot, one-shot in-model streaming does not. Kept for future Macs / future Metal toolchains;
# INKLING_GEMV switches it on.
MODE = os.environ.get("INKLING_GEMV", "0")


def wide(n):
    return n >= 4096


def _config(n):
    """(lanes_per_row, tg_threads) tuned per shape on the M1 (2026-12-03): wider row blocks win on the
    big projections (6528x2304: 46.5 vs MLX 37.6 GB/s; 2304x3072: 45.1 vs 38.8), plain split on kv."""
    return (2, 512) if n > 2048 else (4, 256)


def gemv(x, w, scales, biases, bits=4, lanes_per_row=None, tg_threads=None):
    """x: [IN] bf16; w/scales/biases: one affine-quantized matrix (group 64) like mx.quantize.
    Returns [N] bf16."""
    n, in_dim = w.shape[0], scales.shape[1] * 64
    groups = in_dim // 64
    lpr, tgt = lanes_per_row, tg_threads
    if lpr is None or tgt is None:
        cl, ct = _config(n)
        lpr = lpr or cl
        tgt = tgt or ct
    tg_rows = tgt // 32 * (32 // lpr)
    return _kernel(inputs=[x.reshape(-1), w, scales, biases],
                   template=[("IN", in_dim), ("N", n), ("BITS", bits), ("LPR", lpr),
                             ("TG_ROWS", tg_rows), ("TG_THREADS", tgt), ("T", mx.bfloat16)],
                   grid=((n + tg_rows - 1) // tg_rows * tgt, 1, 1), threadgroup=(tgt, 1, 1),
                   output_shapes=[(n,)], output_dtypes=[mx.bfloat16])[0]


def eligible(layer):
    return (getattr(layer, "mode", None) == "affine" and getattr(layer, "group_size", None) == 64
            and getattr(layer, "bits", None) in (2, 4) and getattr(layer, "biases", None) is not None
            and "bias" not in layer)


if __name__ == "__main__":
    import json
    import os
    import time

    D = 2304
    V = json.load(open(os.path.expanduser(
        "~/InklingData/models/Inkling-2-Mini-MLX-128E-e2-a4/config.json")))["text_config"]["vocab_size"]
    SHAPES = [("qrg fused", 6528, D), ("kv fused", 2048, D), ("o_proj", 2304, 3072), ("lm_head", V, D)]
    per_token = {}
    for name, rows, din in SHAPES:
        w = mx.random.normal((rows, din)).astype(mx.bfloat16) * 0.02
        q, s, b = mx.quantize(w, group_size=64, bits=4)
        x = (mx.random.normal((din,)) * 4).astype(mx.bfloat16)
        got, ref = gemv(x, q, s, b), mx.quantized_matmul(x[None, None], q, s, b, transpose=True,
                                                        group_size=64, bits=4).reshape(-1)
        err = float((mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max()
                    / mx.abs(ref.astype(mx.float32)).max()).item())
        assert err < 2e-2, (name, err)
        for mine, fn in (("mlx", lambda: mx.quantized_matmul(x[None, None], q, s, b, transpose=True,
                                                            group_size=64, bits=4)),
                        ("custom", lambda: gemv(x, q, s, b))):
            fn(); mx.eval(fn())
            t0 = time.perf_counter()
            for _ in range(60):
                outs = [fn() for _ in range(16)]
                mx.eval(*outs)
            dt = (time.perf_counter() - t0) / (60 * 16)
            gb = rows * din * 0.5 / 1e9
            print(f"{name:10s} rows {rows:6d} x {din}: {mine:6s} {dt * 1e6:7.1f} us ({gb / dt:5.1f} GB/s)")
            per_token[(name, mine)] = dt
    for name, _rows, _din in SHAPES[:3]:
        gain = per_token[(name, "mlx")] / per_token[(name, "custom")]
        print(f"{name}: custom/mlx {gain:.2f}x")
    lay = sum(per_token[(n[0], "mlx")] for n in SHAPES[:3]) * 24 * 1e3
    layk = sum(per_token[(n[0], "custom")] for n in SHAPES[:3]) * 24 * 1e3
    print(f"attention projections per token (24 layers): mlx {lay:.1f} ms -> custom {layk:.1f} ms")
