"""Fewer GPU kernels per decode token for Inkling 2 (single sequence, one token at a time).

A stock decode step is ~5.4k small kernels; on an M1 each costs a few microseconds whether it moves 1 KB or 1 MB.
This brings it to ~2.4k (pipelined decode 71.6 -> 61.6 ms/token on e2-a4, identical greedy tokens).
Patches (prefill, batches and speculative verify keep the stock code):
  - loop controllers: the attn/k/v trio as two Metal kernels (was ~48 ops), the mlp one likewise
  - attention residuals: one Metal kernel per call; the blocks' stacked, normalized states are reused
  - layer-input / post-attention RMSNorm + bf16 cast: one Metal kernel per call, all three q/k/v norms at once
  - q/r/gate projections (same input, same 4-bit format) are one quantized matmul; k/v too when they share input
  - those single-token projections run through app/gemv_kernel.py's tuned batch-1 GEMV where it beats
    mx.quantized_matmul (2026-12-03, M1: q/r/gate 46.5 vs 37.6 GB/s, o_proj 45.1 vs 38.8, fused k/v 39.5 vs 37.8)
  - MoE router (scores, top-k, weights) as two Metal kernels and the weighted combine as one (was ~11 ops)
Run this file to check the kernels against the stock modules.
"""
import mlx.core as mx
from mlx_vlm.models.inkling2 import language as L
import gemv_kernel  # tuned batch-1 GEMV for the attention projections (part of the fused setup)

_ORIG = {}
ACTIVE = True  # False: every patched call goes to the stock code (see verify)


# ---- loop controllers -------------------------------------------------------------------------------------
_CTL_HIDDEN = """
    // one simdgroup per hidden row: hidden[c, r] = bf16( dot(bf16(rms(X[c]) ++ rms(M[c])), down[c, r]) )
    uint c = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint r = threadgroup_position_in_grid.x * SGS + sg;
    const device float* xc = X + c * XS;
    const device float* mc = M + c * D;
    threadgroup float red[2][SGS];
    float sx = 0, sm = 0;
    for (uint d = thread_index_in_threadgroup; d < D; d += SGS * 32) { sx += xc[d] * xc[d]; sm += mc[d] * mc[d]; }
    sx = simd_sum(sx); sm = simd_sum(sm);
    if (lane == 0) { red[0][sg] = sx; red[1][sg] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sx = 0; sm = 0;
    for (uint i = 0; i < SGS; i++) { sx += red[0][i]; sm += red[1][i]; }
    float ix = metal::rsqrt(sx / D + eps[0]), im = metal::rsqrt(sm / D + eps[0]);
    const device bfloat16_t* w = down + ((ulong)c * R + r) * (2 * D);
    float acc = 0;
    for (uint d = lane; d < D; d += 32) {
        acc += float(bfloat16_t(xc[d] * ix)) * float(w[d]) + float(bfloat16_t(mc[d] * im)) * float(w[D + d]);
    }
    acc = simd_sum(acc);
    if (lane == 0) hidden[c * R + r] = float(bfloat16_t(acc));
"""
_CTL_OUT = """
    // out[c, d] = (1 - tanh(F[c, d] . h[c])) * X[c, d] + tanh(G[c, d] . h[c]) * M[c, d]   (fg rows: F then G)
    uint d = thread_position_in_grid.x, c = thread_position_in_grid.y;
    if (d >= D) return;
    const device float* h = hidden + c * R;
    const device bfloat16_t* f = fg + ((ulong)c * 2 * D + d) * R;
    const device bfloat16_t* g = f + (ulong)D * R;
    float a = 0, b = 0;
    for (uint i = 0; i < R; i++) { a += h[i] * float(f[i]); b += h[i] * float(g[i]); }
    out[c * D + d] = (1.0f - metal::precise::tanh(a)) * X[c * XS + d] + metal::precise::tanh(b) * M[c * D + d];
"""
_ctl_hidden = mx.fast.metal_kernel(name="inkling_ctl_hidden", input_names=["X", "M", "down", "eps"], output_names=["hidden"],
                                   source=_CTL_HIDDEN)
_ctl_out = mx.fast.metal_kernel(name="inkling_ctl_out", input_names=["X", "M", "hidden", "fg"], output_names=["out"],
                                source=_CTL_OUT)


def _controllers(down, fg, X, M, eps):
    """Loop controllers for one token: down [n, r, 2D] bf16, fg [n, 2D, r] bf16 (forget rows, then gain rows),
    X [n or 1, D] f32 (one row: shared by all n), M [n, D] f32 -> [n, D] f32. Same math as language.MessageController, two kernels instead of ~16 per controller."""
    n, R, D = down.shape[0], down.shape[1], X.shape[-1]
    xs = D if X.shape[0] == n else 0
    sgs = 8
    hidden = _ctl_hidden(inputs=[X, M, down, eps], template=[("D", D), ("R", R), ("SGS", sgs), ("XS", xs)],
                         grid=(R // sgs * sgs * 32, n, 1), threadgroup=(sgs * 32, 1, 1),
                         output_shapes=[(n, R)], output_dtypes=[mx.float32])[0]
    return _ctl_out(inputs=[X, M, hidden, fg], template=[("D", D), ("R", R), ("XS", xs)], grid=(D, n, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(n, D)], output_dtypes=[mx.float32])[0]


def _stack_controllers(ctls):
    down = mx.stack([c.down_weight for c in ctls])
    fg = mx.stack([mx.concatenate([c.forget_weight, c.gain_weight]) for c in ctls])
    return down, fg


_RMS = """
    // one threadgroup per row: out = bf16(x * rsqrt(mean(x^2) + eps) * w)
    uint row = threadgroup_position_in_grid.y, t = thread_index_in_threadgroup;
    const device float* xr = x + row * D;
    const device bfloat16_t* wr = w + row * WS;
    threadgroup float red[32];
    float ss = 0;
    for (uint d = t; d < D; d += 256) ss += xr[d] * xr[d];
    ss = simd_sum(ss);
    if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint i = 0; i < 8; i++) tot += red[i];
    float inv = metal::rsqrt(tot / D + eps[0]);
    for (uint d = t; d < D; d += 256) out[row * D + d] = bfloat16_t(xr[d] * inv * float(wr[d]));
"""
_rms_kernel = mx.fast.metal_kernel(name="inkling_rms_rows", input_names=["x", "w", "eps"], output_names=["out"],
                                   source=_RMS)


def _rms_rows(x, w, eps):
    """nn.RMSNorm(x).astype(bf16) for each row of x [n, D] f32; w [n or 1, D] bf16 (one weight shared by all rows)."""
    n, D = x.shape
    return _rms_kernel(inputs=[x, w, eps], template=[("D", D), ("WS", D if w.shape[0] == n else 0)],
                       grid=(256, n, 1), threadgroup=(256, 1, 1), output_shapes=[(n, D)], output_dtypes=[mx.bfloat16])[0]


def _layer_call(self, x, blocks, cache=None, messages=None, speculative_verify=False):
    if not ACTIVE or speculative_verify or x.shape[:2] != (1, 1) or "_norm_in" not in self.__dict__:
        return _ORIG["layer"](self, x, blocks, cache, messages, speculative_verify=speculative_verify)
    D = x.shape[-1]
    conv = cache[1] if cache is not None else None
    mask = L._cache_padding_mask(conv, 1)
    parts = self.attention_input(blocks, x).reshape(-1, D)  # [1 (sliding) or 3, D] f32
    if messages is not None:
        messages = messages.reshape(4, D)
        parts = _controllers(*self._ctl3, parts, messages[:3], self._eps)
    parts = _rms_rows(parts, self._norm_in, self._eps)
    attn = self.self_attn(*(parts[i:i + 1].reshape(1, 1, D) for i in range(parts.shape[0])), cache=cache,
                          conv_mask=mask)
    residual = self.attn_sconv(attn, conv, mask, residual=None if self.is_block_boundary else x,
                               output_dtype=mx.float32)
    if self.is_block_boundary:
        blocks.append(x)
    hidden = self.mlp_input(blocks, residual).reshape(1, D)
    if messages is not None:
        hidden = _controllers(*self._ctl1, hidden, messages[3:], self._eps)
    hidden = self.mlp(_rms_rows(hidden, self._norm_post, self._eps).reshape(1, 1, D))
    out = self.mlp_sconv(hidden, conv, mask, residual=residual, output_dtype=x.dtype)
    if conv is not None:
        conv.advance(1)
    return out


# ---- attention residuals ----------------------------------------------------------------------------------
_blocks = {}


def _stacked_blocks(blocks):
    key = tuple(id(b) for b in blocks)
    hit = _blocks.get(key)
    if hit is None or any(a is not b for a, b in zip(hit[0], blocks)):
        if len(_blocks) > 64:  # ponytail: drop everything now and then; a step needs ~10 distinct stacks
            _blocks.clear()
        states = mx.stack(blocks, axis=-2).astype(mx.float32)
        hit = _blocks[key] = (tuple(blocks), mx.fast.rms_norm(states, None, 1e-6))
    return hit[1]


_RESIDUAL = """
    // one threadgroup: softmax over [keys of N blocks, rms(partial)] against Q queries, weighted sum of the keys
    constexpr uint J = N + 1, S = TG / 32;
    uint t = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    threadgroup float kp[D];
    threadgroup float red[S][J * Q];
    threadgroup float wts[J * Q];
    float ss = 0;
    for (uint d = t; d < D; d += TG) { float v = float(partial[d]); kp[d] = v; ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) red[sg][0] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint i = 0; i < S; i++) tot += red[i][0];
    float inv = metal::rsqrt(tot / D + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[J * Q];
    for (uint i = 0; i < J * Q; i++) acc[i] = 0;
    for (uint d = t; d < D; d += TG) {
        float k = kp[d] * inv; kp[d] = k;
        for (uint q = 0; q < Q; q++) {
            float qv = query[q * D + d];
            for (uint j = 0; j < N; j++) acc[j * Q + q] += keys[j * D + d] * qv;
            acc[N * Q + q] += k * qv;
        }
    }
    for (uint i = 0; i < J * Q; i++) { float a = simd_sum(acc[i]); if (lane == 0) red[sg][i] = a; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < Q) {
        float sc[J], mx = -INFINITY, sum = 0;
        for (uint j = 0; j < J; j++) {
            float a = 0; for (uint i = 0; i < S; i++) a += red[i][j * Q + t];
            sc[j] = a * metal::rsqrt(float(D)); mx = max(mx, sc[j]);
        }
        for (uint j = 0; j < J; j++) { sc[j] = metal::precise::exp(sc[j] - mx); sum += sc[j]; }
        for (uint j = 0; j < J; j++) wts[j * Q + t] = sc[j] / sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = t; d < D; d += TG)
        for (uint q = 0; q < Q; q++) {
            float o = wts[N * Q + q] * kp[d];
            for (uint j = 0; j < N; j++) o += wts[j * Q + q] * keys[j * D + d];
            out[q * D + d] = o;
        }
"""
_residual_kernel = mx.fast.metal_kernel(name="inkling_attn_residual", input_names=["keys", "partial", "query"],
                                        output_names=["out"], source=_RESIDUAL)


def _residual(keys, partial, query):
    """language._attention_residual(stack([*blocks, partial]), query, normalize_values=True) for one token, with the
    blocks' rms-normalized states precomputed: one kernel instead of ~12."""
    n, D = keys.shape[-2], keys.shape[-1]
    q = query.reshape(-1, D)
    return _residual_kernel(inputs=[keys, partial, q], template=[("N", n), ("Q", q.shape[0]), ("D", D), ("TG", 256)],
                            grid=(256, 1, 1), threadgroup=(256, 1, 1),
                            output_shapes=[(1, 1, q.shape[0], D)], output_dtypes=[mx.float32])[0]


def _residual_call(self, blocks, partial):
    if not ACTIVE or not blocks or partial.shape[:2] != (1, 1) or not self.normalize_values or self.query.dtype != mx.float32:
        return _ORIG["residual"](self, blocks, partial)
    return _residual(_stacked_blocks(blocks), partial, self.query)


# ---- MoE router + combine: route_kernels.py ----------------------------------------------------------
from route_kernels import _combine_routes, _route  # noqa: E402


def _moe_call(self, x, speculative_verify=False):
    if (not ACTIVE or speculative_verify or x.shape[:2] != (1, 1) or self.sharding_group is not None or self.training
            or self.e_score_correction_bias.dtype != mx.float32 or self.gate_weight.shape[0] > 1024):
        return _ORIG["moe"](self, x, speculative_verify=speculative_verify)
    scale = self.__dict__.get("_scale")
    if scale is None:
        scale = self.__dict__["_scale"] = mx.array([self.route_scale], mx.float32)
    D = x.shape[-1]
    idx, w = _route(x.reshape(D), self.gate_weight, self.e_score_correction_bias, self.top_k, scale)
    out = self.switch_mlp(x, idx.reshape(1, 1, -1))
    return _combine_routes(out.reshape(-1, D), w).reshape(1, 1, D)


# ---- attention projections --------------------------------------------------------------------------------
def _fuse(layers):
    """Concatenate quantized linears along their outputs; point each at a view of the fused weights."""
    w, s, b = (mx.concatenate([getattr(l, n) for l in layers]) for n in ("weight", "scales", "biases"))
    mx.eval(w, s, b)
    start = 0
    for l in layers:
        rows = l.weight.shape[0]
        l.weight, l.scales, l.biases = w[start:start + rows], s[start:start + rows], b[start:start + rows]
        start += rows
    return w, s, b, [l.weight.shape[0] for l in layers]


def _qmm(x, fused, bits):
    w, s, b, rows = fused
    # single-token decode: the tuned GEMV beats mx.quantized_matmul on the wide shapes in isolation
    # (app/gemv_kernel.py); INKLING_GEMV=qrg keeps it to those, =1 routes all three, =0 stock everywhere
    if (gemv_kernel.ACTIVE and gemv_kernel.MODE != "0" and bits in (2, 4) and x.shape[:2] == (1, 1)
            and (gemv_kernel.MODE == "1" or gemv_kernel.wide(w.shape[0]))):
        y = gemv_kernel.gemv(x.reshape(-1), w, s, b, bits).reshape(1, 1, -1)
        cuts = [sum(rows[:i + 1]) for i in range(len(rows) - 1)]
        return mx.split(y, cuts, axis=-1)
    y = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=bits)
    cuts = [sum(rows[:i + 1]) for i in range(len(rows) - 1)]
    return mx.split(y, cuts, axis=-1)


@mx.compile
def _gated(out, gate):
    return (out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(out.dtype)


def _attn_call(self, x, key_input=None, value_input=None, cache=None, conv_mask=None):
    if not ACTIVE or x.shape[:2] != (1, 1) or self.sharding_group is not None or "_qrg" not in self.__dict__:
        return _ORIG["attn"](self, x, key_input, value_input, cache, conv_mask)
    cfg = self.config
    kv, conv = cache if cache is not None else (None, None)
    q, r, gate = _qmm(x, self._qrg, self._bits)
    if key_input is None and value_input is None:
        key_input = value_input = x
        k, v = _qmm(x, self._kv, self._bits)
    else:
        key_input = x if key_input is None else key_input
        value_input = x if value_input is None else value_input
        k, v = self.k_proj(key_input), self.v_proj(value_input)
    if self.is_sliding:
        k = self.k_sconv(k, conv, conv_mask)
        v = self.v_sconv(v, conv, conv_mask)
    else:
        k = self.k_sconv(k, key_input, conv, conv_mask)
        v = self.v_sconv(v, value_input, conv, conv_mask)
    q = q.reshape(1, 1, self.n_heads, self.head_dim)
    k = k.reshape(1, 1, self.n_kv, self.head_dim)
    v = v.reshape(1, 1, self.n_kv, self.head_dim)
    r = r.reshape(1, 1, self.n_heads, cfg.d_rel)
    from mlx_vlm.models.inkling2.kernels import prepare_attention_heads
    prepared = prepare_attention_heads(q, k, v, r, self.q_scale, self.rel_scale, cfg.qk_l2_clip_threshold,
                                       cfg.rel_l2_clip_threshold, cfg.rms_norm_eps)
    if prepared is None:
        q = L.l2_clip(q, cfg.qk_l2_clip_threshold, self.q_scale)
        k = L.l2_clip(k, cfg.qk_l2_clip_threshold)
        v = mx.fast.rms_norm(v.astype(mx.float32), None, cfg.rms_norm_eps).astype(x.dtype)
        r = L.l2_clip(r, cfg.rel_l2_clip_threshold, self.rel_scale)
    else:
        q, k, v, r = prepared
    if not self.is_sliding and cfg.log_scaling_n_floor is not None:
        offset = kv.offset if kv is not None else 0
        tau = 1 + cfg.log_scaling_alpha * mx.log(mx.maximum((mx.array(offset) + 1) / cfg.log_scaling_n_floor, 1))
        q = (q.astype(mx.float32) * tau).astype(x.dtype)
        r = (r.astype(mx.float32) * tau).astype(x.dtype)
    q, k, v = (a.transpose(0, 2, 1, 3) for a in (q, k, v))
    if kv is not None:
        k, v = kv.update_and_fetch(k, v)
        if isinstance(kv, L.RotatingKVCache):
            k, v = kv._temporal_order(k), kv._temporal_order(v)
        elif isinstance(kv, L.BatchRotatingKVCache) and kv.rotated:
            k, v = mx.roll(k, -kv._idx, axis=2), mx.roll(v, -kv._idx, axis=2)
    size = k.shape[2]
    mask = L.banded_additive_mask(r, self.rel_proj.astype(x.dtype), size - 1, size, self.sliding, self.rel_extent,
                                  left_padding=getattr(kv, "left_padding", None), shape_ref=k)
    mask = mx.concatenate([mask, self.sink_proj(x).transpose(0, 2, 1)[..., None]], axis=-1)
    if isinstance(kv, L.AttentionSinkKVCache):
        k, v = kv.with_sink(size)
    else:
        k = mx.concatenate([k, mx.zeros((1, self.n_kv, 1, self.head_dim), k.dtype)], axis=2)
        v = mx.concatenate([v, mx.zeros((1, self.n_kv, 1, self.head_dim), v.dtype)], axis=2)
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5, mask=mask)
    out = out.transpose(0, 2, 1, 3).reshape(1, 1, -1)
    inp = _gated(out, gate)
    if (gemv_kernel.ACTIVE and gemv_kernel.MODE == "1" and gemv_kernel.eligible(self.o_proj)
            and inp.shape[:2] == (1, 1)):
        return gemv_kernel.gemv(inp.reshape(-1), self.o_proj.weight, self.o_proj.scales,
                                self.o_proj.biases, self.o_proj.bits).reshape(1, 1, -1)
    return self.o_proj(inp)


def _fusable(layers):
    return all(getattr(l, "mode", None) == "affine" and getattr(l, "group_size", None) == 64
               and getattr(l, "biases", None) is not None and "bias" not in l for l in layers) \
        and len({l.bits for l in layers}) == 1


def enable(model):
    """Patch the classes once and prepare per-layer fused weights. Returns the number of layers prepared."""
    if not _ORIG:
        _ORIG.update(layer=L.DecoderLayer.__call__, residual=L.AttentionResidual.__call__,
                     attn=L.Attention.__call__, moe=L.SparseMoE.__call__)
        L.DecoderLayer.__call__ = _layer_call
        L.AttentionResidual.__call__ = _residual_call
        L.Attention.__call__ = _attn_call
        L.SparseMoE.__call__ = _moe_call
    n = 0
    for _, m in model.named_modules():
        if isinstance(m, L.DecoderLayer) and m.attention_input is not None:
            norms = [m.input_layernorm] if m.is_sliding else [m.q_input_layernorm, m.k_input_layernorm,
                                                                m.v_input_layernorm]
            m.__dict__["_eps"] = mx.array([norms[0].eps], mx.float32)
            m.__dict__["_norm_in"] = mx.stack([nm.weight for nm in norms])
            m.__dict__["_norm_post"] = m.post_attention_layernorm.weight[None]
            if "controllers" in m:
                c = m.controllers
                assert c["attn"].eps == norms[0].eps
                m.__dict__["_ctl3"] = _stack_controllers([c["attn"], c["k"], c["v"]])
                m.__dict__["_ctl1"] = _stack_controllers([c["mlp"]])
            mx.eval(m._norm_in, m._norm_post, getattr(m, "_ctl3", None), getattr(m, "_ctl1", None))
        elif isinstance(m, L.Attention) and m.sharding_group is None:
            a = m
            if _fusable([a.q_proj, a.r_proj, a.gate_proj]) and _fusable([a.k_proj, a.v_proj]) \
                    and a.q_proj.bits == a.k_proj.bits:
                a.__dict__["_bits"] = a.q_proj.bits
                a.__dict__["_qrg"] = _fuse([a.q_proj, a.r_proj, a.gate_proj])
                a.__dict__["_kv"] = _fuse([a.k_proj, a.v_proj])
                n += 1
    return n


# "Explain how a hash map works, step by step, with an example in Python." in Inkling 2's tokenizer
_PROMPT = [100887, 150202, 149878, 156518, 150874, 152221, 11, 151093, 149910, 151093, 11, 149899, 149916, 150438,
           149881, 152743, 13]


def _kl(p_logits, q_logits):
    lp, lq = p_logits - mx.logsumexp(p_logits), q_logits - mx.logsumexp(q_logits)
    return (mx.exp(lp) * (lp - lq)).sum().item()


def verify(model, steps=8):
    """Pick the fastest correct setup on this Mac: stock, fused (this module), or fused + lowbit_kernel's expert
    matmuls. Each step decodes one stock token through a *fresh* prompt cache (teacher-forced on the stock run's
    inputs): a setup counts only if its next-token distributions match stock (KL mean < 0.02, max < 0.1) and it is
    faster. A fresh cache per step keeps bf16 rounding drift from compounding through the KV cache, which made the
    absolute threshold k-dependent (6 experts: drift 0.012, 5: 0.111, same kernel error — measured 2026-12-03,
    bench/probe_k5.py: per-element ulp noise is identical at k 5 and 6). The per-step error itself is <= 0.006.
    Speed is measured separately, steady-state on one shared cache (first decode after a fresh prefill is
    noisy and flipped the expert kernel on/off between starts). Sets ACTIVE / lowbit_kernel.ACTIVE and
    returns a one-line report. Takes a few seconds."""
    global ACTIVE
    import time
    import lowbit_kernel
    from mlx_vlm.models import cache as C
    lm = model.language_model

    def run(fused, lowbit, feed=None):
        """Step i decodes feed[i] after prefilling _PROMPT + feed[:i] through a *fresh* prompt cache, so
        logits[i] is the next-token distribution for the same prefix in every setup, with no bf16 drift
        compounding through the KV cache (that made the threshold k-dependent; see the docstring above).
        Correctness only — timing is measured separately, steady-state on one shared cache, because a
        first decode after a fresh prefill is noisy and flipped the expert kernel on/off between starts."""
        global ACTIVE
        import lowbit_kernel
        ACTIVE, lowbit_kernel.ACTIVE, gemv_kernel.ACTIVE = fused, lowbit, fused
        if feed is None:  # the stock run picks its own greedy token sequence first
            c = C.make_prompt_cache(lm)
            y = mx.argmax(lm(mx.array(_PROMPT)[None], cache=c).logits[:, -1], -1)
            feed = []
            for _ in range(steps):
                feed.append(int(y.item()))
                y = mx.argmax(lm(y[:, None], cache=c).logits[:, -1], -1)
                mx.eval(y)
        inputs, logits = [], []
        for i in range(steps):
            c = C.make_prompt_cache(lm)  # fresh cache: this step's error only
            mx.eval(lm(mx.array(_PROMPT + feed[:i])[None], cache=c).logits)  # prefill, stock path, eager
            y = mx.array([feed[i]])
            inputs.append(feed[i])
            logits.append(lm(y[:, None], cache=c).logits[:, -1].astype(mx.float32))
            mx.eval(logits[-1])
        return inputs, logits

    def timed(fused, lowbit, feed):
        """Steady-state per-token time: decode the feed on ONE shared cache, drop the first two steps."""
        global ACTIVE
        import lowbit_kernel
        ACTIVE, lowbit_kernel.ACTIVE, gemv_kernel.ACTIVE = fused, lowbit, fused
        c = C.make_prompt_cache(lm)
        mx.eval(lm(mx.array(_PROMPT)[None], cache=c).logits)
        times = []
        for i in range(steps):
            out = lm(mx.array([feed[i]])[:, None], cache=c).logits[:, -1]
            t = time.perf_counter()
            mx.eval(out)
            times.append(time.perf_counter() - t)
        return sorted(times[2:])[len(times[2:]) // 2]

    setups = {"fused + expert kernel": (True, True), "fused": (True, False)}
    best, report = (False, False), []
    try:
        run(False, False)  # warm-up: loads lazy weights, compiles stock kernels
        stock = run(False, False)
        best_ms = timed(False, False, stock[0])
        report.append(f"stock {best_ms * 1e3:.0f} ms")
        for name, flags in setups.items():
            try:
                run(*flags, feed=stock[0])  # warm-up: compiles the custom kernels
                got = run(*flags, feed=stock[0])
                kls = [_kl(a, b) for a, b in zip(stock[1], got[1])]
                ok = sum(kls) / len(kls) < 0.02 and max(kls) < 0.1
                ms = timed(*flags, stock[0]) if ok else float("inf")
                report.append(f"{name} {ms * 1e3:.0f} ms (KL {max(kls):.3f}{'' if ok else ', MISMATCH'})")
                if ok and ms < best_ms:
                    best, best_ms = flags, ms
            except Exception as e:  # e.g. a GPU limit, or a newer mlx-vlm changed the internals these patches copy
                report.append(f"{name} failed: {type(e).__name__}: {e}")
    except Exception as e:
        report.append(f"check failed: {type(e).__name__}: {e}")
    ACTIVE, lowbit_kernel.ACTIVE = best
    chosen = next((n for n, f in setups.items() if f == best), "stock")
    return f"using {chosen} on this Mac (per token: " + ", ".join(report) + ")"


if __name__ == "__main__":  # controllers kernel vs language.MessageController on random weights
    import types
    from mlx_vlm.models.inkling2 import language as L
    D, R = 2304, 64
    cfg = types.SimpleNamespace(loop_config=types.SimpleNamespace(gate_rank=R), hidden_size=D, rms_norm_eps=1e-6)
    ctls = [L.MessageController(cfg) for _ in range(3)]
    for c in ctls:
        c.down_weight = (mx.random.normal(c.down_weight.shape) * 0.02).astype(mx.bfloat16)
        c.forget_weight = (mx.random.normal(c.forget_weight.shape) * 0.1).astype(mx.bfloat16)
        c.gain_weight = (mx.random.normal(c.gain_weight.shape) * 0.1).astype(mx.bfloat16)
    eps = mx.array([1e-6], mx.float32)
    for rows in (3, 1):
        X, M = mx.random.normal((rows, D)), mx.random.normal((3, D))
        ref = mx.stack([c(X[min(i, rows - 1)][None, None], M[i][None, None])[0, 0] for i, c in enumerate(ctls)])
        got = _controllers(*_stack_controllers(ctls), X, M, eps)
        err = mx.abs(ref - got).max().item()
        assert err < 1e-2, err
        print(f"controllers, {rows} input row(s): max abs err {err:.2e}")
    for n, q, dt in ((1, 1, mx.float32), (7, 3, mx.bfloat16), (9, 1, mx.float32)):
        blocks = [mx.random.normal((1, 1, D)) for _ in range(n)]
        partial, query = mx.random.normal((1, 1, D)).astype(dt), mx.random.normal((q, D) if q > 1 else (D,))
        ref = L._attention_residual(mx.stack([*blocks, partial], axis=-2), query, True)
        got = _residual(_stacked_blocks(blocks), partial, query)
        err = mx.abs(ref - got).max().item()
        assert ref.shape == got.shape and err < 1e-4, (ref.shape, got.shape, err)
        print(f"residual, {n} blocks, {q} queries: max abs err {err:.2e}")
    E, K = 128, 6
    W, bias = (mx.random.normal((E, D)) * 0.02).astype(mx.bfloat16), mx.random.normal((E,)) * 0.1
    for trial in range(20):
        x = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
        ri, rw = L._route(x, W, bias, K, 2.5)
        gi, gw = _route(x.reshape(D), W, bias, K, mx.array([2.5]))
        assert sorted(ri[0, 0].tolist()) == sorted(gi.tolist()), (ri, gi)
        rmap = dict(zip(ri[0, 0].tolist(), rw[0, 0].tolist()))
        werr = max(abs(rmap[i] - v) for i, v in zip(gi.tolist(), gw.tolist()))
        assert werr < 1e-5, werr
        out = mx.random.normal((K, D)).astype(mx.bfloat16)
        cerr = mx.abs(L._combine_routes(out[None, None], gw[None, None]) - _combine_routes(out, gw)).max().item()
        assert cerr <= 2 ** -6, cerr
    print(f"router: same experts in 20/20 trials, weight err {werr:.1e}; combine err {cerr:.1e}")
