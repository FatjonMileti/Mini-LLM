"""
A cleaned-up educational GPT implementation.

Install:
    pip install torch tiktoken

Important:
    This creates a randomly initialized GPT-style model. It demonstrates the
    architecture, but it will NOT generate meaningful text until trained or
    loaded with pretrained weights.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import tiktoken


# ---------------------------------------------------------------------------
# 1. Tokenization and next-token dataset
# ---------------------------------------------------------------------------

class GPTDataset(Dataset):
    """Create input/target windows for next-token prediction."""

    def __init__(
        self,
        text: str,
        tokenizer,
        max_length: int,
        stride: int,
    ) -> None:
        if max_length < 1:
            raise ValueError("max_length must be at least 1.")
        if stride < 1:
            raise ValueError("stride must be at least 1.")

        token_ids = tokenizer.encode(
            text,
            allowed_special={"<|endoftext|>"},
        )

        if len(token_ids) <= max_length:
            raise ValueError(
                f"Need at least max_length + 1 tokens; got {len(token_ids)} "
                f"tokens for max_length={max_length}."
            )

        self.inputs = []
        self.targets = []

        # +1 includes the last complete input/target window.
        for start in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[start : start + max_length]
            target_chunk = token_ids[start + 1 : start + max_length + 1]

            self.inputs.append(torch.tensor(input_chunk, dtype=torch.long))
            self.targets.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int):
        return self.inputs[index], self.targets[index]


def create_dataloader(
    text: str,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDataset(text, tokenizer, max_length, stride)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


# ---------------------------------------------------------------------------
# 2. Model configuration
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    vocab_size: int = 50257
    context_length: int = 256
    emb_dim: int = 768
    n_heads: int = 12
    n_layers: int = 12
    drop_rate: float = 0.1
    qkv_bias: bool = False


# ---------------------------------------------------------------------------
# 3. Causal multi-head self-attention
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()

        if d_out % num_heads != 0:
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

        # True marks future positions that must not be attended to.
        causal_mask = torch.triu(
            torch.ones(context_length, context_length, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, _ = x.shape

        if num_tokens > self.causal_mask.size(0):
            raise ValueError("Sequence exceeds the configured context length.")

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # (batch, tokens, channels) -> (batch, heads, tokens, head_dim)
        keys = keys.view(
            batch_size, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        queries = queries.view(
            batch_size, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        values = values.view(
            batch_size, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)

        scores = queries @ keys.transpose(-2, -1)
        scores = scores / (self.head_dim ** 0.5)

        mask = self.causal_mask[:num_tokens, :num_tokens]
        scores = scores.masked_fill(mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        context = weights @ values
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, num_tokens, self.d_out)

        return self.resid_dropout(self.out_proj(context))


# ---------------------------------------------------------------------------
# 4. Transformer block
# ---------------------------------------------------------------------------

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
        self.att = MultiHeadAttention(
            d_in=cfg.emb_dim,
            d_out=cfg.emb_dim,
            context_length=cfg.context_length,
            dropout=cfg.drop_rate,
            num_heads=cfg.n_heads,
            qkv_bias=cfg.qkv_bias,
        )
        self.ff = FeedForward(cfg.emb_dim)
        self.norm1 = nn.LayerNorm(cfg.emb_dim)
        self.norm2 = nn.LayerNorm(cfg.emb_dim)
        self.drop_shortcut = nn.Dropout(cfg.drop_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-layer normalization with residual connections.
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x


# ---------------------------------------------------------------------------
# 5. GPT language model
# ---------------------------------------------------------------------------

class GPTModel(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.emb_dim)
        self.drop_emb = nn.Dropout(cfg.drop_rate)

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.final_norm = nn.LayerNorm(cfg.emb_dim)
        self.out_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch_size, sequence_length).")

        _, seq_len = token_ids.shape
        if seq_len > self.cfg.context_length:
            raise ValueError("Input sequence exceeds context_length.")

        positions = torch.arange(seq_len, device=token_ids.device)
        x = self.tok_emb(token_ids) + self.pos_emb(positions)
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)

        # Logits have shape (batch_size, sequence_length, vocab_size).
        return self.out_head(x)


# ---------------------------------------------------------------------------
# 6. Next-token loss and text generation
# ---------------------------------------------------------------------------

def next_token_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy loss for next-token prediction."""
    batch_size, seq_len, vocab_size = logits.shape
    return nn.functional.cross_entropy(
        logits.reshape(batch_size * seq_len, vocab_size),
        targets.reshape(batch_size * seq_len),
    )


@torch.no_grad()
def generate_text(
    model: GPTModel,
    token_ids: torch.Tensor,
    max_new_tokens: int,
    context_size: Optional[int] = None,
) -> torch.Tensor:
    """Greedy decoding: repeatedly append the most likely next token."""
    model.eval()
    context_size = context_size or model.cfg.context_length

    for _ in range(max_new_tokens):
        current_context = token_ids[:, -context_size:]
        logits = model(current_context)
        next_token_logits = logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        token_ids = torch.cat((token_ids, next_token), dim=1)

    return token_ids


# ---------------------------------------------------------------------------
# 7. Small runnable smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(123)

    # A small configuration keeps the smoke test lighter than GPT-124M.
    config = GPTConfig(
        vocab_size=50257,
        context_length=128,
        emb_dim=128,
        n_heads=4,
        n_layers=2,
        drop_rate=0.0,
    )

    tokenizer = tiktoken.get_encoding("gpt2")
    prompt = "Every effort moves you"
    input_ids = torch.tensor(
        tokenizer.encode(prompt), dtype=torch.long
    ).unsqueeze(0)

    model = GPTModel(config)
    model.eval()

    logits = model(input_ids)
    print("Input shape:", tuple(input_ids.shape))
    print("Logits shape:", tuple(logits.shape))

    # Demonstrate the training loss calculation with shifted targets.
    if input_ids.size(1) >= 2:
        example_inputs = input_ids[:, :-1]
        example_targets = input_ids[:, 1:]
        example_logits = model(example_inputs)
        loss = next_token_loss(example_logits, example_targets)
        print("Example next-token loss:", round(loss.item(), 4))

    output_ids = generate_text(
        model=model,
        token_ids=input_ids.clone(),
        max_new_tokens=6,
    )
    print("Generated:", tokenizer.decode(output_ids[0].tolist()))
    print(
        "\nNote: this model has random weights. The generated text is a "
        "shape/flow demonstration, not meaningful language generation."
    )
