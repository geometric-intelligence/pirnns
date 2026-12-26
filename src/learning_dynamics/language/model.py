"""The minimal one-block decoder-only Transformer used for TinyStories."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TinyStoriesTransformerConfig:
    vocab_size: int = 4096
    context_length: int = 256
    d_model: int = 256
    n_heads: int = 4
    d_mlp: int = 1024
    n_loops: int = 1
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.context_length <= 0:
            raise ValueError("vocab_size and context_length must be positive")
        if self.d_model <= 0 or self.d_mlp <= 0 or self.n_heads <= 0:
            raise ValueError("model dimensions must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_loops <= 0:
            raise ValueError("n_loops must be positive")
        if self.init_std <= 0:
            raise ValueError("init_std must be positive")

    def to_dict(self) -> dict:
        return asdict(self)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: TinyStoriesTransformerConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.d_head = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=True)
        self.output = nn.Linear(config.d_model, config.d_model, bias=True)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, time, width = hidden.shape
        qkv = self.qkv(hidden).view(
            batch, time, 3, self.n_heads, self.d_head
        )
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, time, width)
        return self.output(attended)


class TransformerBlock(nn.Module):
    def __init__(self, config: TinyStoriesTransformerConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = nn.LayerNorm(config.d_model)
        self.mlp_in = nn.Linear(config.d_model, config.d_mlp, bias=True)
        self.mlp_out = nn.Linear(config.d_mlp, config.d_model, bias=True)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.attention(self.attention_norm(hidden))
        mlp_hidden = F.gelu(self.mlp_in(self.mlp_norm(hidden)), approximate="tanh")
        return hidden + self.mlp_out(mlp_hidden)


class TinyStoriesTransformer(nn.Module):
    """One physical Transformer block, optionally reused for recurrent depth."""

    def __init__(self, config: TinyStoriesTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(
            config.context_length, config.d_model
        )
        self.block = TransformerBlock(config)
        self.final_norm = nn.LayerNorm(config.d_model)
        self.apply(self._initialize_module)

    def _initialize_module(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, time]")
        if token_ids.shape[1] > self.config.context_length:
            raise ValueError(
                f"sequence length {token_ids.shape[1]} exceeds context "
                f"{self.config.context_length}"
            )
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        for _ in range(self.config.n_loops):
            hidden = self.block(hidden)
        hidden = self.final_norm(hidden)
        logits = F.linear(hidden, self.token_embedding.weight)
        if return_hidden:
            return logits, hidden
        return logits

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, time]")
        if temperature < 0.0:
            raise ValueError("temperature must be nonnegative")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must lie in (0, 1]")
        generated = token_ids
        finished = torch.zeros(
            generated.shape[0], dtype=torch.bool, device=generated.device
        )
        for _ in range(max_new_tokens):
            context = generated[:, -self.config.context_length :]
            next_logits = self(context)[:, -1, :]
            if temperature == 0.0:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                probabilities = torch.softmax(next_logits, dim=-1)
                if top_p < 1.0:
                    sorted_probabilities, sorted_indices = torch.sort(
                        probabilities, descending=True, dim=-1
                    )
                    cumulative = sorted_probabilities.cumsum(dim=-1)
                    remove = cumulative - sorted_probabilities >= top_p
                    sorted_probabilities = sorted_probabilities.masked_fill(
                        remove, 0.0
                    )
                    sorted_probabilities /= sorted_probabilities.sum(
                        dim=-1, keepdim=True
                    )
                    sampled = torch.multinomial(
                        sorted_probabilities,
                        num_samples=1,
                        generator=generator,
                    )
                    next_token = sorted_indices.gather(-1, sampled)
                else:
                    next_token = torch.multinomial(
                        probabilities,
                        num_samples=1,
                        generator=generator,
                    )
            if eos_token_id is not None:
                next_token = torch.where(
                    finished[:, None],
                    torch.full_like(next_token, eos_token_id),
                    next_token,
                )
                finished |= next_token[:, 0].eq(eos_token_id)
            generated = torch.cat((generated, next_token), dim=1)
            if eos_token_id is not None and bool(finished.all()):
                break
        return generated


def optimizer_parameter_groups(
    model: TinyStoriesTransformer, weight_decay: float
) -> list[dict]:
    """Decay only matrix weights belonging to linear transformations."""
    decay_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, nn.Linear)
    }
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for parameter in model.parameters():
        (decay if id(parameter) in decay_ids else no_decay).append(parameter)
    if set(map(id, decay)) & set(map(id, no_decay)):
        raise RuntimeError("optimizer parameter groups overlap")
    if len(decay) + len(no_decay) != len(list(model.parameters())):
        raise RuntimeError("optimizer parameter grouping omitted parameters")
    return [
        {"params": decay, "weight_decay": float(weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]
