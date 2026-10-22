"""kupe-spark2.0-150m: from-scratch PyTorch implementation.

An independent implementation of the architecture shape publicly disclosed
for FrontiersMind/Nandi-Mini-150M: RoPE positional encoding, RMSNorm,
SwiGLU MLP, grouped-query attention (GQA), a factorized + tied token
embedding, and layer-sharing (a small number of physical transformer blocks,
each applied more than once, to multiply effective depth without multiplying
parameter count). No code or weights from that model are used here.

    from kupe_model.config import DEFAULT_CONFIG
    from kupe_model.modeling import KupeSparkForCausalLM
    model = KupeSparkForCausalLM(DEFAULT_CONFIG)
    logits = model(input_ids).logits
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import KupeSparkConfig


# --------------------------------------------------------------------------- #
# Norm / rotary / core building blocks
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (self.weight * x.to(dtype))


class RotaryEmbedding(nn.Module):
    """Precomputes cos/sin tables; `apply_rotary` rotates q/k in place-ish."""

    def __init__(self, head_dim: int, max_position_embeddings: int, theta: float = 10_000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position_embeddings = max_position_embeddings

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype):
        # position_ids: (batch, seq)
        freqs = torch.einsum("bi,j->bij", position_ids.float(), self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)          # (batch, seq, head_dim)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor,
                         cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (batch, heads, seq, head_dim); cos/sin: (batch, seq, head_dim) -> unsqueeze heads dim
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """(batch, kv_heads, seq, head_dim) -> (batch, kv_heads * n_rep, seq, head_dim)"""
    if n_rep == 1:
        return x
    b, kvh, s, d = x.shape
    x = x[:, :, None, :, :].expand(b, kvh, n_rep, s, d)
    return x.reshape(b, kvh * n_rep, s, d)


# --------------------------------------------------------------------------- #
# Attention (GQA) and MLP (SwiGLU)
# --------------------------------------------------------------------------- #
class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: KupeSparkConfig):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.n_rep = self.num_heads // self.num_kv_heads
        self.head_dim = cfg.head_dim
        h = cfg.hidden_size

        self.q_proj = nn.Linear(h, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(h, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, h, bias=False)
        self.dropout = cfg.attention_dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
               attn_mask: Optional[torch.Tensor],
               kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None):
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_kv_cache = (k, v)

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=attn_mask is None and kv_cache is None,
        )
        out = out.transpose(1, 2).contiguous().view(b, s, -1)
        return self.o_proj(out), new_kv_cache


class SwiGLU(nn.Module):
    def __init__(self, cfg: KupeSparkConfig):
        super().__init__()
        h, i = cfg.hidden_size, cfg.intermediate_size
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: KupeSparkConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin, attn_mask, kv_cache=None):
        residual = x
        h = self.input_layernorm(x)
        attn_out, new_kv_cache = self.self_attn(h, cos, sin, attn_mask, kv_cache)
        x = residual + attn_out

        residual = x
        h = self.post_attention_layernorm(x)
        x = residual + self.mlp(h)
        return x, new_kv_cache


# --------------------------------------------------------------------------- #
# Factorized + tied embedding
# --------------------------------------------------------------------------- #
class FactorizedTiedEmbedding(nn.Module):
    """vocab -> rank -> hidden, with the SAME two matrices used to (a) embed
    input ids and (b) project final hidden states back to vocab logits. This
    keeps the embedding table small (~vocab*rank + rank*hidden instead of
    ~vocab*hidden) but means the tensor takes gradient from EVERY position in
    every sequence, on both the input and output side — the most sensitive
    tensor in the model. A too-high LR shows up here first, as the loss going
    flat-then-NaN rather than diverging smoothly."""

    def __init__(self, cfg: KupeSparkConfig):
        super().__init__()
        self.vocab_size = cfg.vocab_size
        self.rank = cfg.embedding_rank
        self.hidden_size = cfg.hidden_size
        # embed: id -> rank vector; project: rank vector -> hidden
        self.embed_factor = nn.Parameter(torch.empty(cfg.vocab_size, cfg.embedding_rank))
        self.embed_project = nn.Parameter(torch.empty(cfg.embedding_rank, cfg.hidden_size))
        nn.init.normal_(self.embed_factor, mean=0.0, std=0.02)
        nn.init.normal_(self.embed_project, mean=0.0, std=0.02)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        factor = F.embedding(input_ids, self.embed_factor)   # (b, s, rank)
        return factor @ self.embed_project                    # (b, s, hidden)

    def logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # tied: reuse the SAME two matrices, transposed, to go back to vocab.
        rank_space = hidden_states @ self.embed_project.t()   # (b, s, rank)
        return rank_space @ self.embed_factor.t()               # (b, s, vocab)


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    kv_caches: Optional[list] = None


class KupeSparkModel(nn.Module):
    """The backbone: embedding -> N physical blocks, each run
    `layer_share_factor` times in sequence -> final norm.

    Compute is `num_physical_layers * layer_share_factor` effective layers,
    but parameters are only `num_physical_layers` blocks' worth — and every
    physical block receives gradient from EACH of its passes, summed. That
    inflates the effective per-block learning rate versus a non-shared model
    of the same depth, which is why the training config here stays
    conservative on peak LR relative to the parameter count."""

    def __init__(self, cfg: KupeSparkConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = FactorizedTiedEmbedding(cfg)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_physical_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
               position_ids: Optional[torch.Tensor] = None,
               kv_caches: Optional[list] = None) -> tuple[torch.Tensor, list]:
        b, s = input_ids.shape
        device = input_ids.device

        if position_ids is None:
            # kv_caches[layer][pass] is a (k, v) tuple once primed; every
            # pass at a given generation step has the same cached length.
            past_len = kv_caches[0][0][0].shape[2] if kv_caches is not None else 0
            position_ids = torch.arange(past_len, past_len + s, device=device).unsqueeze(0).expand(b, -1)

        cos, sin = self.rotary_emb(position_ids, dtype=self.embed_tokens.embed_project.dtype)

        attn_mask = None
        if attention_mask is not None:
            # additive mask: 0 for attend, -inf for masked. Combine padding
            # mask with causal structure via SDPA's own is_causal path when
            # there's no padding; build an explicit mask when there is.
            causal = torch.full((s, s), float("-inf"), device=device).triu(1)
            pad = (1.0 - attention_mask[:, None, None, :].float()) * float("-inf")
            pad = torch.nan_to_num(pad, nan=0.0)
            attn_mask = (causal[None, None, :, :] + pad)

        x = self.embed_tokens.embed(input_ids)
        new_kv_caches = []
        for i, block in enumerate(self.layers):
            # Layer sharing runs the SAME physical block `layer_share_factor`
            # times per forward. Those repeated passes are NOT sequential
            # generation steps — pass 2 attends over the full sequence again,
            # it does not continue from pass 1's KV cache. So each pass gets
            # its OWN cache slot, independent of the other passes; only
            # separate `forward()` CALLS (real generation steps) extend a
            # given pass's cache. Getting this wrong silently doubles the
            # attended sequence length on every pass after the first.
            layer_caches = kv_caches[i] if kv_caches is not None else [None] * self.cfg.layer_share_factor
            new_layer_caches = []
            for p in range(self.cfg.layer_share_factor):
                x, updated_cache = block(x, cos, sin, attn_mask, layer_caches[p])
                new_layer_caches.append(updated_cache)
            new_kv_caches.append(new_layer_caches)

        return self.norm(x), new_kv_caches


class KupeSparkForCausalLM(nn.Module):
    def __init__(self, cfg: KupeSparkConfig = None):
        super().__init__()
        self.cfg = cfg or KupeSparkConfig()
        self.model = KupeSparkModel(self.cfg)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
               labels: Optional[torch.Tensor] = None,
               position_ids: Optional[torch.Tensor] = None,
               kv_caches: Optional[list] = None) -> CausalLMOutput:
        hidden, new_kv_caches = self.model(input_ids, attention_mask, position_ids, kv_caches)
        logits = self.model.embed_tokens.logits(hidden)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return CausalLMOutput(logits=logits, loss=loss, kv_caches=new_kv_caches)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 32,
                temperature: float = 1.0, top_k: int = 0,
                eos_token_id: Optional[int] = None) -> torch.Tensor:
        """Simple greedy/top-k autoregressive generation with KV caching —
        for smoke-testing and qualitative checks, not a production server."""
        self.eval()
        kv_caches = None
        generated = input_ids
        cur_input = input_ids
        for _ in range(max_new_tokens):
            out = self.forward(cur_input, kv_caches=kv_caches)
            kv_caches = out.kv_caches
            next_logits = out.logits[:, -1, :] / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(next_logits, top_k)
                next_logits[next_logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, 1) if temperature > 0 else probs.argmax(-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            cur_input = next_token
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break
        return generated

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = (p for p in self.parameters() if not trainable_only or p.requires_grad)
        return sum(p.numel() for p in params)
