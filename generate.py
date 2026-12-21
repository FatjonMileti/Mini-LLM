import torch

from model import (
    GPTConfig,
    GPTModel,
    get_tokenizer,
    text_to_token_ids,
    token_ids_to_text,
    generate_text,
)


def main():
    # Choose CPU or GPU automatically.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load the checkpoint.
    checkpoint = torch.load(
        "gpt_checkpoint.pt",
        map_location=device,
        weights_only=True,
    )

    # Recreate the exact architecture used during training.
    config = GPTConfig(**checkpoint["config"])
    model = GPTModel(config).to(device)

    # Restore the learned weights.
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Prepare the prompt.
    tokenizer = get_tokenizer()
    prompt = "Every effort moves you"
    token_ids = text_to_token_ids(prompt, tokenizer, device=device)

    # Generate new text.
    with torch.no_grad():
        output_ids = generate_text(
            model=model,
            token_ids=token_ids,
            max_new_tokens=50,
            context_size=config.context_length,
            temperature=0.8,
            top_k=25,
        )

    print("\nGenerated text:")
    print(token_ids_to_text(output_ids, tokenizer))


if __name__ == "__main__":
    main()