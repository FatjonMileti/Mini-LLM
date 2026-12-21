"""Train the educational GPT model on a small plain-text corpus.

Install: python -m pip install torch tiktoken matplotlib
Run from the directory containing model.py: python train.py

The default model is deliberately small. Training on the short demo story is
for learning the training loop, not for producing a capable general-purpose LLM.
"""

import time
import urllib.request
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from model import (
    GPTConfig,
    GPTModel,
    create_dataloader,
    generate_text,
    get_tokenizer,
    text_to_token_ids,
    token_ids_to_text,
)

DATA_PATH = Path("the-verdict.txt")
DATA_URL = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/"
    "main/ch02/01_main-chapter-code/the-verdict.txt"
)


def load_text(path: Path = DATA_PATH) -> str:
    """Load the corpus locally, downloading it once if it is not present."""
    if not path.exists():
        print(f"Downloading example text to {path} ...")
        try:
            with urllib.request.urlopen(DATA_URL, timeout=20) as response:
                text = response.read().decode("utf-8")
        except Exception as exc:
            raise RuntimeError(
                f"Could not download the example corpus ({exc}). "
                f"Place a UTF-8 text file at {path} and run again."
            ) from exc
        path.write_text(text, encoding="utf-8")
        return text
    return path.read_text(encoding="utf-8")


def calc_loss_batch(input_batch, target_batch, model, device) -> torch.Tensor:
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target_batch.reshape(-1),
    )


def calc_loss_loader(data_loader, model, device, num_batches: Optional[int] = None) -> float:
    if len(data_loader) == 0:
        return float("nan")
    limit = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    if limit <= 0:
        return float("nan")

    total_loss = 0.0
    model.eval()
    with torch.no_grad():
        for batch_index, (inputs, targets) in enumerate(data_loader):
            if batch_index >= limit:
                break
            total_loss += calc_loss_batch(inputs, targets, model, device).item()
    return total_loss / limit


def evaluate_model(model, train_loader, val_loader, device, eval_iter: Optional[int] = None):
    was_training = model.training
    train_loss = calc_loss_loader(train_loader, model, device, eval_iter)
    val_loss = calc_loss_loader(val_loader, model, device, eval_iter)
    model.train(was_training)
    return train_loss, val_loss


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs: int,
    eval_freq: int,
    eval_iter: Optional[int],
    start_context: str,
    tokenizer,
):
    if num_epochs < 1 or eval_freq < 1:
        raise ValueError("num_epochs and eval_freq must be positive.")

    train_losses, val_losses, tokens_seen, steps_seen = [], [], [], []
    tokens_count = 0
    global_step = 0
    start_time = time.time()

    for epoch in range(num_epochs):
        model.train()
        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            # Gradient clipping helps avoid occasional unstable updates.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tokens_count += inputs.numel()
            global_step += 1
            if global_step % eval_freq == 0 or global_step == 1:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                tokens_seen.append(tokens_count)
                steps_seen.append(global_step)
                print(
                    f"Epoch {epoch + 1}/{num_epochs} | step {global_step:05d} | "
                    f"train loss {train_loss:.3f} | val loss {val_loss:.3f}"
                )

        model.eval()
        prompt_ids = text_to_token_ids(start_context, tokenizer, device=device)
        sample_ids = generate_text(
            model, prompt_ids, max_new_tokens=40,
            context_size=model.cfg.context_length, temperature=0.8, top_k=25,
        )
        print("Sample:", token_ids_to_text(sample_ids, tokenizer).replace("\n", " "))
        print("-" * 72)

    elapsed_minutes = (time.time() - start_time) / 60
    print(f"Training finished in {elapsed_minutes:.2f} minutes.")
    return train_losses, val_losses, tokens_seen, steps_seen


def plot_losses(steps_seen, tokens_seen, train_losses, val_losses, output_path="loss-plot.png"):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Skipping plot: install matplotlib with `python -m pip install matplotlib`.")
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps_seen, train_losses, label="Training loss")
    ax.plot(steps_seen, val_losses, label="Validation loss")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f"Saved loss plot to {output_path}")
    plt.close(fig)


def main():
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    text = load_text()
    # Split by characters before tokenization to keep validation text separate.
    split_index = int(0.90 * len(text))
    train_text, val_text = text[:split_index], text[split_index:]
    tokenizer = get_tokenizer()

    # A small educational model is more suitable for this tiny sample corpus.
    config = GPTConfig(
        vocab_size=50257,
        context_length=64,
        emb_dim=128,
        n_heads=4,
        n_layers=2,
        drop_rate=0.1,
    )
    batch_size = 2
    train_loader = create_dataloader(
        train_text, batch_size=batch_size, max_length=config.context_length,
        stride=config.context_length, shuffle=True, drop_last=True, tokenizer=tokenizer,
    )
    val_loader = create_dataloader(
        val_text, batch_size=batch_size, max_length=config.context_length,
        stride=config.context_length, shuffle=False, drop_last=False, tokenizer=tokenizer,
    )

    model = GPTModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    train_losses, val_losses, tokens_seen, steps_seen = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=5,
        eval_freq=5,
        eval_iter=5,
        start_context="Every effort moves you",
        tokenizer=tokenizer,
    )

    plot_losses(steps_seen, tokens_seen, train_losses, val_losses)
    torch.save(
        {"model_state_dict": model.state_dict(), "config": config.__dict__},
        "gpt_checkpoint.pt",
    )
    print("Saved checkpoint to gpt_checkpoint.pt")

    prompt_ids = text_to_token_ids("Every effort moves you", tokenizer, device=device)
    model.eval()
    output_ids = generate_text(
        model, prompt_ids, max_new_tokens=40,
        context_size=config.context_length, temperature=0.8, top_k=25,
    )
    print("\nFinal sample:\n", token_ids_to_text(output_ids, tokenizer))
    print("\nReminder: this is a tiny from-scratch training demo, not a capable pretrained LLM.")


if __name__ == "__main__":
    main()
