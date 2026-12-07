"""MiniCPM5 MoE (openbmb/MiniCPM5-15B-A2.5B) for mlx-vlm, which has its tool parser but not the model.

Model code ported from open mlx-lm PR #2124 (commit a39ade67) to mlx-vlm's text-model interface; register() makes
mlx-vlm find it under model_type "minicpm5_moe". prepare(model) after loading adds the single-token decode path:
router + combine as route_kernels.py's Metal kernels, q/k/v and the shared expert's gate/up as one matmul each
(M1, 8-bit head build: 25.7 -> 27.0 tok/s, next-token KL 0.003). verify(model) keeps it only where it matches the
stock code and is faster on this Mac, like fused_decode.verify for Inkling.
"""
import sys
from dataclasses import dataclass
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.activations import swiglu
from mlx_vlm.models.base import BaseModelConfig, LanguageModelOutput, create_attention_mask, scaled_dot_product_attention
from mlx_vlm.models.deepseek_v3.language import group_expert_select
from mlx_vlm.models.switch_layers import SwitchGLU

import route_kernels

FAST = True  # single-token decode path (verify() sets it per Mac)


def register():
    sys.modules["mlx_vlm.models.minicpm5_moe"] = sys.modules[__name__]


@dataclass
class ModelConfig(BaseModelConfig):
    model_type: str = "minicpm5_moe"
    hidden_size: int = 2048
    intermediate_size: int = 8192
    moe_intermediate_size: int = 512
    vocab_size: int = 130560
    num_hidden_layers: int = 28
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    n_routed_experts: int = 160
    n_shared_experts: int = 1
    num_experts_per_tok: int = 16
    first_k_dense_replace: int = 1
    routed_scaling_factor: float = 1.0
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_parameters: Optional[dict] = None
    rope_scaling: Optional[dict] = None
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    attention_bias: bool = False
    mlp_bias: bool = False
    use_gated_attention: bool = False
    tie_word_embeddings: bool = False
    hidden_act: str = "silu"


class ActivationDtypeLinear(nn.QuantizedLinear):
    def __call__(self, x):
        return super().__call__(x).astype(x.dtype)


class Linear(nn.Linear):
    def to_quantized(self, group_size=None, bits=None, mode="affine", **kw):
        return ActivationDtypeLinear.from_linear(self, group_size, bits, mode)


def _fused(x, f):
    w, s, b, cuts, bits = f
    y = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=bits).astype(x.dtype)
    return mx.split(y, cuts, axis=-1)


class MLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, bias=False):
        super().__init__()
        self.gate_proj = Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = Linear(intermediate_size, hidden_size, bias=bias)

    def __call__(self, x):
        if FAST and "_gu" in self.__dict__:
            gate, up = _fused(x, self._gu)
        else:
            gate, up = self.gate_proj(x), self.up_proj(x)
        return self.down_proj(swiglu(gate, up))


class Router(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.weight = mx.zeros((args.n_routed_experts, args.hidden_size))
        self.e_score_correction_bias = mx.zeros((args.n_routed_experts,))

    def __call__(self, x):
        a = self.args
        logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        return group_expert_select(logits, self.e_score_correction_bias, a.num_experts_per_tok, a.n_group,
                                   a.topk_group, 1.0, a.norm_topk_prob)


class MoE(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.gate = Router(args)
        self.switch_mlp = SwitchGLU(args.hidden_size, args.moe_intermediate_size, args.n_routed_experts,
                                    bias=args.mlp_bias)
        self.shared_experts = (MLP(args.hidden_size, args.moe_intermediate_size * args.n_shared_experts, args.mlp_bias)
                               if args.n_shared_experts else None)
        self.routed_scaling_factor = args.routed_scaling_factor

    def __call__(self, x):
        if FAST and x.shape[:2] == (1, 1) and "_scale" in self.__dict__:  # one decode token: 3 kernels, not ~14 ops
            D = x.shape[-1]
            idx, w = route_kernels._route(x.reshape(D), self.gate.weight, self._bias,
                                          self.gate.args.num_experts_per_tok, self._scale)
            out = self.switch_mlp(x, idx.reshape(1, 1, -1)).reshape(-1, D)
            routed = route_kernels._combine_routes(out, w).reshape(1, 1, D)
        else:
            indices, scores = self.gate(x)
            experts = self.switch_mlp(x, indices)
            routed = ((experts * scores[..., None]).sum(-2) * self.routed_scaling_factor).astype(x.dtype)
        if self.shared_experts is not None:
            routed = routed + self.shared_experts(x)
        return routed


class Attention(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.gated = args.use_gated_attention
        self.scale = self.head_dim ** -0.5
        q_dim, kv_dim, b = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim, args.attention_bias
        self.q_proj = Linear(args.hidden_size, q_dim * (2 if self.gated else 1), bias=b)
        self.k_proj = Linear(args.hidden_size, kv_dim, bias=b)
        self.v_proj = Linear(args.hidden_size, kv_dim, bias=b)
        self.o_proj = Linear(q_dim, args.hidden_size, bias=b)
        p = args.rope_parameters or args.rope_scaling or {}
        if p.get("rope_type", p.get("type", "default")) != "default":
            raise ValueError("MiniCPM5 MoE requires full-head RoPE without scaling.")
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=p.get("rope_theta", args.rope_theta))

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        if FAST and "_qkv" in self.__dict__:
            q, k, v = _fused(x, self._qkv)
        else:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = q.reshape(B, L, self.n_heads, -1)
        if self.gated:  # checkpoint rows alternate query and gate within each head
            q, gate = mx.split(q, 2, axis=-1)
        k = k.reshape(B, L, self.n_kv_heads, self.head_dim)
        v = v.reshape(B, L, self.n_kv_heads, self.head_dim)
        offset = cache.offset if cache is not None else 0
        q = self.rope(q.transpose(0, 2, 1, 3), offset=offset)
        k = self.rope(k.transpose(0, 2, 1, 3), offset=offset)
        v = v.transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask).transpose(0, 2, 1, 3)
        if self.gated:
            out = out * mx.sigmoid(gate)
        return self.o_proj(out.reshape(B, L, -1))


class DecoderLayer(nn.Module):
    def __init__(self, args, dense):
        super().__init__()
        self.self_attn = Attention(args)
        self.mlp = MLP(args.hidden_size, args.intermediate_size, args.mlp_bias) if dense else MoE(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x, mask=None, cache=None):
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class MiniCPM5(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i < args.first_k_dense_replace) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, inputs, cache=None, inputs_embeds=None):
        h = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h, cache[0])
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)
        return self.norm(h)


class LanguageModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        if args.hidden_act != "silu":
            raise ValueError("Expected a MiniCPM5 MoE checkpoint with SwiGLU.")
        self.args = args
        self.model_type = args.model_type
        self.model = MiniCPM5(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs, cache=None, inputs_embeds=None, mask=None, **kwargs):
        h = self.model(inputs, cache, inputs_embeds)
        logits = self.model.embed_tokens.as_linear(h) if self.args.tie_word_embeddings else self.lm_head(h)
        return LanguageModelOutput(logits=logits)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        from mlx_vlm.models.cache import KVCache
        return [KVCache() for _ in self.layers]


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config)

    def __call__(self, input_ids, pixel_values=None, mask=None, cache=None, **kwargs):
        return self.language_model(input_ids, cache=cache, **{k: v for k, v in kwargs.items() if k == "inputs_embeds"})

    def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        from mlx_vlm.models.base import InputEmbeddingsFeatures
        return InputEmbeddingsFeatures(inputs_embeds=self.language_model.model.embed_tokens(input_ids))

    def sanitize(self, weights):
        return {(k if k.startswith("language_model.") else f"language_model.{k}"): v for k, v in weights.items()}

    @property
    def cast_predicate(self):
        return lambda k: "e_score_correction_bias" not in k

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()


# ---- decode fast path ---------------------------------------------------------------------------------------------
def _fuse(layers):
    """Concatenate quantized linears along their outputs; point each at a view of the fused weights."""
    w, s, b = (mx.concatenate([getattr(l, n) for l in layers]) for n in ("weight", "scales", "biases"))
    mx.eval(w, s, b)
    start, cuts = 0, []
    for l in layers:
        rows = l.weight.shape[0]
        l.weight, l.scales, l.biases = w[start:start + rows], s[start:start + rows], b[start:start + rows]
        start += rows
        cuts.append(start)
    return w, s, b, cuts[:-1], layers[0].bits


def _fusable(layers):
    return all(isinstance(l, nn.QuantizedLinear) and l.group_size == 64 and getattr(l, "mode", "affine") == "affine"
               and getattr(l, "biases", None) is not None and "bias" not in l for l in layers) \
        and len({l.bits for l in layers}) == 1


def prepare(model):
    """Fused projection weights and router constants for the fast path (same memory: the layers become views)."""
    for layer in model.language_model.layers:
        a = layer.self_attn
        if _fusable([a.q_proj, a.k_proj, a.v_proj]):
            a.__dict__["_qkv"] = _fuse([a.q_proj, a.k_proj, a.v_proj])
        m = layer.mlp
        mlp = m if isinstance(m, MLP) else m.shared_experts
        if mlp is not None and _fusable([mlp.gate_proj, mlp.up_proj]):
            mlp.__dict__["_gu"] = _fuse([mlp.gate_proj, mlp.up_proj])
        if isinstance(m, MoE):
            args = m.gate.args
            # route_kernels' top-k always normalizes, ranks by sigmoid + bias, one threadgroup of E threads
            if args.norm_topk_prob and args.n_group == 1 and args.n_routed_experts <= 1024:
                m.__dict__["_scale"] = mx.array([m.routed_scaling_factor], mx.float32)
                m.__dict__["_bias"] = m.gate.e_score_correction_bias.astype(mx.float32)
                mx.eval(m._scale, m._bias)


# "Explain how a hash map works, step by step, with an example in Python." in MiniCPM5's tokenizer
_PROMPT = [77524, 1070, 280, 32906, 5197, 4003, 33, 3848, 471, 3848, 33, 401, 305, 1946, 310, 21417, 35]


def verify(model, steps=8):
    """Stock vs fast path: next-token KL on the stock run's tokens (teacher-forced, one cache) must stay small
    (mean < 0.02, max < 0.1; M1: ~0.003) and the fast path must be faster. Sets FAST; returns a one-line report."""
    global FAST
    import time
    lm = model.language_model

    def run(fast, feed=None):
        global FAST
        FAST = fast
        c = lm.make_cache()
        out = lm(mx.array(_PROMPT)[None], cache=c).logits[0, -1]
        toks, logits, times = [], [], []
        for i in range(steps):
            t = int(mx.argmax(out).item()) if feed is None else feed[i]
            toks.append(t)
            t0 = time.perf_counter()
            out = lm(mx.array([[t]]), cache=c).logits[0, -1].astype(mx.float32)
            mx.eval(out)
            times.append(time.perf_counter() - t0)
            logits.append(out)
        return toks, logits, sorted(times[2:])[len(times[2:]) // 2]

    def kl(p, q):
        lp, lq = p - mx.logsumexp(p), q - mx.logsumexp(q)
        return (mx.exp(lp) * (lp - lq)).sum().item()

    try:
        run(False)  # warm-up
        toks, ref, _ = run(False)
        run(True, toks)  # warm-up: compiles the kernels
        _, got, _ = run(True, toks)
        kls = [kl(a, b) for a, b in zip(ref, got)]
        ok = sum(kls) / len(kls) < 0.02 and max(kls) < 0.1
        # the gain is ~5 % (~2 ms): one 8-step run each flipped the choice (M1: 43 vs 48 ms, then 44 vs 43), so time
        # 24 steps each, alternating stock/fast twice, best median per setup
        steps, times = 24, {False: [], True: []}
        for fast in (False, True, False, True):
            times[fast].append(run(fast, toks * 3)[2])
        stock_ms, fast_ms = min(times[False]), min(times[True])
        FAST = ok and fast_ms < stock_ms
        return (f"using {'fast decode' if FAST else 'stock code'} on this Mac (per token: stock {stock_ms * 1e3:.0f} ms, "
                f"fast {fast_ms * 1e3:.0f} ms (KL {max(kls):.3f}{'' if ok else ', MISMATCH'}))")
    except Exception as e:  # e.g. a GPU limit, or a newer mlx-vlm changed the helpers this file uses
        FAST = False
        return f"fast decode unavailable, using stock code ({type(e).__name__}: {e})"
