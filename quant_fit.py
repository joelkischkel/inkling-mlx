"""Affine quantization fit shared by requant.py (Inkling) and minicpm5/requant_attn.py. Needs only mlx.core."""
import mlx.core as mx


def fit_mse(w, group, bits, dtype, refine=2):
    """Affine quantization of w [out, in] that minimizes squared error per group (mx.quantize uses min/max):
    try clipping the range by 0..3/7 at each end (3-bit sources sit on a 1/7 grid), keep the best per group,
    then refit scale/bias by least squares for the chosen codes. Returns (packed uint32, scales, biases) like mx.quantize."""
    n = 2 ** bits - 1
    g = w.astype(mx.float32).reshape(-1, group)
    lo0, hi0 = g.min(-1, keepdims=True), g.max(-1, keepdims=True)
    rng = hi0 - lo0

    def codes(s, b):
        return mx.clip(mx.round((g - b) / mx.maximum(s, 1e-12)), 0, n)

    def err(s, b, q):
        return ((q * s + b - g) ** 2).sum(-1, keepdims=True)

    best_s, best_b = rng / n, lo0
    best_e = err(best_s, best_b, codes(best_s, best_b))
    for a in range(4):
        for c in range(4):
            if a + c == 0:
                continue
            lo, hi = lo0 + rng * a / 7, hi0 - rng * c / 7
            s = (hi - lo) / n
            e = err(s, lo, codes(s, lo))
            better = e < best_e
            best_s, best_b, best_e = mx.where(better, s, best_s), mx.where(better, lo, best_b), mx.minimum(e, best_e)
    for _ in range(refine):  # least-squares scale/bias for the current codes, then re-assign codes
        q = codes(best_s, best_b)
        qm, wm = q.mean(-1, keepdims=True), g.mean(-1, keepdims=True)
        var = ((q - qm) ** 2).sum(-1, keepdims=True)
        s = mx.where(var > 0, ((q - qm) * (g - wm)).sum(-1, keepdims=True) / mx.maximum(var, 1e-12), best_s)
        s = mx.where(s > 0, s, best_s)
        b = wm - s * qm
        e = err(s, b, codes(s, b))
        better = e < best_e
        best_s, best_b, best_e = mx.where(better, s, best_s), mx.where(better, b, best_b), mx.minimum(e, best_e)
    s, b = best_s.astype(dtype), best_b.astype(dtype)  # round to storage dtype before choosing final codes
    q = codes(s.astype(mx.float32), b.astype(mx.float32)).astype(mx.uint32).reshape(w.shape[0], -1, 32 // bits)
    packed = (q << (mx.arange(32 // bits, dtype=mx.uint32) * bits)).sum(-1).astype(mx.uint32)
    return packed, s.reshape(w.shape[0], -1), b.reshape(w.shape[0], -1)
