"""kupe-spark2.0-150m architecture config.

Shape matches the publicly disclosed architecture of FrontiersMind/Nandi-Mini-150M
(RoPE, RMSNorm, SwiGLU, GQA, factorized+tied embedding, layer-sharing) — this
is an independent from-scratch implementation of that shape, not a copy of
Nandi's code or weights.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class KupeSparkConfig:
    vocab_size: int = 131_072
    hidden_size: int = 832
    embedding_rank: int = 196          # factorized embedding bottleneck: vocab -> rank -> hidden
    intermediate_size: int = 2240      # SwiGLU expansion (~2.7x hidden, rounded to a multiple of 64)
    num_physical_layers: int = 16
    layer_share_factor: int = 2        # each physical block runs this many times -> 32 effective
    num_attention_heads: int = 16      # head_dim = 832 / 16 = 52
    num_kv_heads: int = 4              # grouped-query attention: 16 query heads -> 4 kv heads (4:1 grouping)
    max_position_embeddings: int = 2048
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-5
    attention_dropout: float = 0.0
    tie_embeddings: bool = True
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    def __post_init__(self):
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size {self.hidden_size} not divisible by "
                f"num_attention_heads {self.num_attention_heads}"
            )
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads {self.num_attention_heads} not divisible by "
                f"num_kv_heads {self.num_kv_heads}"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def effective_layers(self) -> int:
        return self.num_physical_layers * self.layer_share_factor

    def param_count(self) -> int:
        """Analytic parameter count, for sanity-checking against the ~150M target."""
        h, r, v = self.hidden_size, self.embedding_rank, self.vocab_size
        embed = v * r + r * h                      # factorize: vocab->rank, rank->hidden
        if not self.tie_embeddings:
            embed += r * h + v * r                  # separate output head, same factorization

        head_dim = self.head_dim
        q = h * (self.num_attention_heads * head_dim)
        kv = 2 * h * (self.num_kv_heads * head_dim)  # k_proj + v_proj
        o = (self.num_attention_heads * head_dim) * h
        attn = q + kv + o

        mlp = 3 * h * self.intermediate_size          # gate_proj + up_proj + down_proj (SwiGLU)

        norms = 2 * h                                  # input_layernorm + post_attention_layernorm
        per_block = attn + mlp + norms
        blocks = per_block * self.num_physical_layers  # PHYSICAL blocks — shared weights, counted once
        final_norm = h
        return embed + blocks + final_norm


DEFAULT_CONFIG = KupeSparkConfig()
