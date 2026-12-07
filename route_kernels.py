"""MoE router (sigmoid scores + bias, top-k, normalized weights) and weighted combine as Metal kernels, for one
decode token. Needs only mlx.core, so models outside mlx-vlm (minicpm5/) can share it with fused_decode.py."""
import mlx.core as mx


# ---- MoE router + combine ---------------------------------------------------------------------------------
_ROUTE_SCORES = """
    // one simdgroup per expert: scores[e] = sigmoid(x . W[e])   (fp32 accumulation, like language._route)
    uint e = threadgroup_position_in_grid.x * (TG / 32) + simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    if (e >= E) return;
    const device auto* wr = w + (ulong)e * D;
    float a = 0;
    for (uint d = lane; d < D; d += 32) a += float(x[d]) * float(wr[d]);
    a = simd_sum(a);
    if (lane == 0) scores[e] = 1.0f / (1.0f + metal::precise::exp(-a));
"""
_ROUTE_TOPK = """
    // one thread per expert: rank by score + bias (ties: lower index first), keep the top K in rank order,
    // weights = score / (sum of kept scores + 1e-20) * route_scale
    threadgroup float key[E];
    threadgroup float kept[K];
    uint t = thread_index_in_threadgroup;
    float s = scores[t], kv = s + bias[t];
    key[t] = kv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = 0;
    for (uint j = 0; j < E; j++) { float o = key[j]; rank += (o > kv) || (o == kv && j < t); }
    if (rank < K) { idx[rank] = t; kept[rank] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < K) {
        float sum = 0;
        for (uint i = 0; i < K; i++) sum += kept[i];
        wts[t] = kept[t] / (sum + 1e-20f) * scale[0];
    }
"""
_COMBINE = """
    // y[d] = bf16( sum_k float(out[k, d]) * w[k] )   (language._combine_routes for one token)
    uint d = thread_position_in_grid.x;
    if (d >= D) return;
    float a = 0;
    for (uint k = 0; k < K; k++) a += float(out[k * D + d]) * w[k];
    y[d] = static_cast<T>(a);
"""
_route_scores = mx.fast.metal_kernel(name="inkling_route_scores", input_names=["x", "w"], output_names=["scores"],
                                     source=_ROUTE_SCORES)
_route_topk = mx.fast.metal_kernel(name="inkling_route_topk", input_names=["scores", "bias", "scale"],
                                   output_names=["idx", "wts"], source=_ROUTE_TOPK)
_combine = mx.fast.metal_kernel(name="inkling_combine_routes", input_names=["out", "w"], output_names=["y"],
                                source=_COMBINE)


def _route(x, weight, bias, top_k, scale):
    """language._route for one token: x [D], weight [E, D], bias [E] f32, scale [1] f32 -> (idx [K] u32, w [K] f32).
    Experts come out in rank order rather than argpartition's (only the combine's sum order differs)."""
    E, D = weight.shape
    scores = _route_scores(inputs=[x, weight], template=[("E", E), ("D", D), ("TG", 256)],
                           grid=((E + 7) // 8 * 256, 1, 1), threadgroup=(256, 1, 1),
                           output_shapes=[(E,)], output_dtypes=[mx.float32])[0]
    return _route_topk(inputs=[scores, bias, scale], template=[("E", E), ("K", top_k)], grid=(E, 1, 1),
                       threadgroup=(E, 1, 1), output_shapes=[(top_k,), (top_k,)],
                       output_dtypes=[mx.uint32, mx.float32])


def _combine_routes(out, w):
    K, D = out.shape[-2], out.shape[-1]
    return _combine(inputs=[out, w], template=[("K", K), ("D", D), ("T", out.dtype)], grid=(D, 1, 1),
                    threadgroup=(256, 1, 1), output_shapes=[(D,)], output_dtypes=[out.dtype])[0]
