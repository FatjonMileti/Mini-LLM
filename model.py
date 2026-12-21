"""Educational GPT model and text utilities.

Install dependencies with: python -m pip install torch tiktoken
This is a GPT-style architecture initialized with random weights, not a pretrained LLM.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import tiktoken


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    context_length: int = 128
    emb_dim: int = 128
    n_heads: int = 4
    n_layers: int = 2
    drop_rate: float = 0.1
    qkv_bias: bool = False

    def __post_init__(self) -> None:
        if self.context_length < 1 or self.emb_dim < 1 or self.n_layers < 1:
            raise ValueError("context_length, emb_dim, and n_layers must be positive.")
        if self.n_heads < 1 or self.emb_dim % self.n_heads != 0:
            raise ValueError("emb_dim must be divisible by a positive n_heads value.")
        if not 0.0 <= self.drop_rate < 1.0:
            raise ValueError("drop_rate must be in the range [0, 1).")


class GPTDataset(Dataset):
    """Sliding-window dataset for next-token prediction."""

    def __init__(self, text: str, tokenizer, max_length: int, stride: int) -> None:
        if max_length < 1 or stride < 1:
            raise ValueError("max_length and stride must be positive.")
        token_ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        if len(token_ids) <= max_length:
            raise ValueError(
                f"Text has {len(token_ids)} tokens; at least {max_length + 1} are needed. "
                "Reduce context_length or provide more text."
            )

        self.inputs = []
        self.targets = []
        for start in range(0, len(token_ids) - max_length, stride):
            self.inputs.append(torch.tensor(token_ids[start:start + max_length], dtype=torch.long))
            self.targets.append(torch.tensor(token_ids[start + 1:start + max_length + 1], dtype=torch.long))

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int):
        return self.inputs[index], self.targets[index]


def get_tokenizer():
    return tiktoken.get_encoding("gpt2")


def create_dataloader(
    text: str,
    batch_size: int = 4,
    max_length: int = 128,
    stride: Optional[int] = None,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    tokenizer=None,
) -> DataLoader:
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    tokenizer = tokenizer or get_tokenizer()
    stride = max_length if stride is None else stride
    dataset = GPTDataset(text, tokenizer, max_length, stride)
    if drop_last and len(dataset) < batch_size:
        raise ValueError(
            f"Dataset contains only {len(dataset)} windows, fewer than batch_size={batch_size}. "
            "Reduce batch_size/context_length or use more training text."
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in: int, d_out: int, context_length: int,
                 dropout: float, num_heads: int, qkv_bias: bool = False) -> None:
        super().__init__()
        if num_heads < 1 or d_out % num_heads != 0:
            raise ValueError("d_out must be divisible by num_heads.")
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        mask = torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, _ = x.shape
        if num_tokens > self.causal_mask.size(0):
            raise ValueError("Input sequence exceeds the configured context length.")

        keys = self.W_key(x).view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = self.W_query(x).view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = self.W_value(x).view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        scores = (queries @ keys.transpose(-2, -1)) / (self.head_dim ** 0.5)
        scores = scores.masked_fill(self.causal_mask[:num_tokens, :num_tokens], float("-inf"))
        weights = self.attn_dropout(torch.softmax(scores, dim=-1))
        context = (weights @ values).transpose(1, 2).contiguous()
        context = context.view(batch_size, num_tokens, self.d_out)
        return self.resid_dropout(self.out_proj(context))


class FeedForward(nn.Module):
    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.att = MultiHeadAttention(cfg.emb_dim, cfg.emb_dim, cfg.context_length,
                                      cfg.drop_rate, cfg.n_heads, cfg.qkv_bias)
        self.ff = FeedForward(cfg.emb_dim)
        self.norm1 = nn.LayerNorm(cfg.emb_dim)
        self.norm2 = nn.LayerNorm(cfg.emb_dim)
        self.drop_shortcut = nn.Dropout(cfg.drop_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_shortcut(self.att(self.norm1(x)))
        x = x + self.drop_shortcut(self.ff(self.norm2(x)))
        return x


class GPTModel(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.emb_dim)
        self.drop_emb = nn.Dropout(cfg.drop_rate)
        self.trf_blocks = nn.Sequential(*(TransformerBlock(cfg) for _ in range(cfg.n_layers)))
        self.final_norm = nn.LayerNorm(cfg.emb_dim)
        self.out_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch_size, sequence_length).")
        _, seq_len = token_ids.shape
        if seq_len == 0 or seq_len > self.cfg.context_length:
            raise ValueError("Sequence length must be between 1 and context_length.")
        positions = torch.arange(seq_len, device=token_ids.device)
        x = self.drop_emb(self.tok_emb(token_ids) + self.pos_emb(positions))
        x = self.final_norm(self.trf_blocks(x))
        return self.out_head(x)


def text_to_token_ids(text: str, tokenizer=None, device=None) -> torch.Tensor:
    tokenizer = tokenizer or get_tokenizer()
    ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)


def token_ids_to_text(token_ids: torch.Tensor, tokenizer=None) -> str:
    tokenizer = tokenizer or get_tokenizer()
    ids = token_ids.detach().cpu().tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return tokenizer.decode(ids)


def generate_text(
    model: GPTModel,
    token_ids: torch.Tensor,
    max_new_tokens: int,
    context_size: Optional[int] = None,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    eos_id: Optional[int] = None,
) -> torch.Tensor:
    """Generate tokens greedily (temperature=0) or by sampling (temperature>0)."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")
    if temperature < 0:
        raise ValueError("temperature cannot be negative.")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1.")
    context_size = min(context_size or model.cfg.context_length, model.cfg.context_length)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = model(token_ids[:, -context_size:])[:, -1, :]
                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    top_values, _ = torch.topk(logits, k)
                    cutoff = top_values[:, -1].unsqueeze(-1)
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                if temperature > 0:
                    probabilities = torch.softmax(logits / temperature, dim=-1)
                    next_token = torch.multinomial(probabilities, num_samples=1)
                else:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                token_ids = torch.cat((token_ids, next_token), dim=1)
                if eos_id is not None and torch.all(next_token.squeeze(-1) == eos_id):
                    break
    finally:
        model.train(was_training)
    return token_ids


# Backwards-compatible name used in the earlier tutorial.
generate_text_simple = generate_text
