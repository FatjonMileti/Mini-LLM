"""Load OpenAI GPT-2 Small (124M) weights into the custom model.py implementation.

Based on the weight-mapping approach in Sebastian Raschka's
"Build a Large Language Model (From Scratch)", Chapter 5.

Run from the directory containing model.py:
    python -m pip install torch tiktoken numpy requests tqdm "tensorflow>=2.15"
    python load_gpt2_weights.py

The first run downloads the original GPT-2 checkpoint (about 500 MB), maps its
weights into model.py, saves a reusable PyTorch checkpoint, and generates text.
Later runs can use --from-cache to load the converted PyTorch checkpoint without
re-downloading or parsing the TensorFlow checkpoint.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch

from model import GPTConfig, GPTModel, get_tokenizer, text_to_token_ids, token_ids_to_text, generate_text

BASE_DIR = Path(__file__).resolve().parent
GPT2_DIR = BASE_DIR / "gpt2"
CONVERTED_CHECKPOINT = BASE_DIR / "gpt2-124M-pytorch.pt"
DOWNLOAD_SCRIPT = BASE_DIR / "gpt_download.py"
DOWNLOAD_SCRIPT_URL = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/"
    "main/ch05/01_main-chapter-code/gpt_download.py"
)


def ensure_raschka_download_script() -> None:
    """Download the helper from the author's official example repository if absent."""
    if DOWNLOAD_SCRIPT.exists():
        return
    print(f"Downloading Raschka's GPT-2 download helper to {DOWNLOAD_SCRIPT.name}...")
    urllib.request.urlretrieve(DOWNLOAD_SCRIPT_URL, DOWNLOAD_SCRIPT)


def assign_parameter(parameter: torch.nn.Parameter, array: np.ndarray, name: str) -> None:
    """Copy a NumPy weight into a parameter after checking its shape."""
    tensor = torch.as_tensor(array, dtype=parameter.dtype, device=parameter.device)
    if tuple(parameter.shape) != tuple(tensor.shape):
        raise ValueError(
            f"Shape mismatch for {name}: model has {tuple(parameter.shape)}, "
            f"checkpoint has {tuple(tensor.shape)}"
        )
    with torch.no_grad():
        parameter.copy_(tensor)


def load_weights_into_gpt(model: GPTModel, params: dict) -> None:
    """Map the original GPT-2 TensorFlow parameter dictionary into model.py."""
    assign_parameter(model.tok_emb.weight, params["wte"], "token embeddings")
    assign_parameter(model.pos_emb.weight, params["wpe"], "position embeddings")

    if len(params["blocks"]) != len(model.trf_blocks):
        raise ValueError(
            f"Layer count mismatch: model has {len(model.trf_blocks)} layers, "
            f"checkpoint has {len(params['blocks'])}"
        )

    for i, block_params in enumerate(params["blocks"]):
        block = model.trf_blocks[i]
        attn = block_params["attn"]

        # GPT-2 stores Q, K, and V in one combined projection matrix/bias.
        q_w, k_w, v_w = np.split(attn["c_attn"]["w"], 3, axis=-1)
        q_b, k_b, v_b = np.split(attn["c_attn"]["b"], 3, axis=-1)
        assign_parameter(block.att.W_query.weight, q_w.T, f"blocks.{i}.query.weight")
        assign_parameter(block.att.W_key.weight, k_w.T, f"blocks.{i}.key.weight")
        assign_parameter(block.att.W_value.weight, v_w.T, f"blocks.{i}.value.weight")
        assign_parameter(block.att.W_query.bias, q_b, f"blocks.{i}.query.bias")
        assign_parameter(block.att.W_key.bias, k_b, f"blocks.{i}.key.bias")
        assign_parameter(block.att.W_value.bias, v_b, f"blocks.{i}.value.bias")

        assign_parameter(
            block.att.out_proj.weight, attn["c_proj"]["w"].T,
            f"blocks.{i}.attention_output.weight"
        )
        assign_parameter(
            block.att.out_proj.bias, attn["c_proj"]["b"],
            f"blocks.{i}.attention_output.bias"
        )

        mlp = block_params["mlp"]
        assign_parameter(block.ff.layers[0].weight, mlp["c_fc"]["w"].T, f"blocks.{i}.ff_in.weight")
        assign_parameter(block.ff.layers[0].bias, mlp["c_fc"]["b"], f"blocks.{i}.ff_in.bias")
        assign_parameter(block.ff.layers[2].weight, mlp["c_proj"]["w"].T, f"blocks.{i}.ff_out.weight")
        assign_parameter(block.ff.layers[2].bias, mlp["c_proj"]["b"], f"blocks.{i}.ff_out.bias")

        assign_parameter(block.norm1.weight, block_params["ln_1"]["g"], f"blocks.{i}.ln1.weight")
        assign_parameter(block.norm1.bias, block_params["ln_1"]["b"], f"blocks.{i}.ln1.bias")
        assign_parameter(block.norm2.weight, block_params["ln_2"]["g"], f"blocks.{i}.ln2.weight")
        assign_parameter(block.norm2.bias, block_params["ln_2"]["b"], f"blocks.{i}.ln2.bias")

    assign_parameter(model.final_norm.weight, params["g"], "final_norm.weight")
    assign_parameter(model.final_norm.bias, params["b"], "final_norm.bias")

    # GPT-2 ties the output projection weights to the token embedding weights.
    model.out_head.weight = model.tok_emb.weight


def make_gpt2_config(settings: dict) -> GPTConfig:
    """Build the matching GPT-2 config; dropout is disabled for inference."""
    return GPTConfig(
        vocab_size=int(settings["n_vocab"]),
        context_length=int(settings["n_ctx"]),
        emb_dim=int(settings["n_embd"]),
        n_heads=int(settings["n_head"]),
        n_layers=int(settings["n_layer"]),
        drop_rate=0.0,
        qkv_bias=True,
    )


def load_converted_checkpoint(path: Path, device: torch.device) -> tuple[GPTModel, dict]:
    # weights_only=True avoids loading arbitrary Python objects from a checkpoint.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = GPTConfig(**checkpoint["config"])
    model = GPTModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    # Re-establish weight tying if the checkpoint was serialized with separate keys.
    model.out_head.weight = model.tok_emb.weight
    model.eval()
    return model, checkpoint.get("settings", {})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-cache", action="store_true",
        help="Load the already converted gpt2-124M-pytorch.pt file instead of downloading GPT-2.",
    )
    parser.add_argument("--prompt", default="Every effort moves you", help="Text prompt to continue.")
    parser.add_argument("--max-new-tokens", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy decoding; >0 = sampling.")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.from_cache:
        if not CONVERTED_CHECKPOINT.exists():
            raise FileNotFoundError(
                f"{CONVERTED_CHECKPOINT} not found. Run without --from-cache first to download and convert GPT-2."
            )
        model, settings = load_converted_checkpoint(CONVERTED_CHECKPOINT, device)
        print(f"Loaded converted weights from {CONVERTED_CHECKPOINT}")
    else:
        ensure_raschka_download_script()
        # Import only after ensuring the helper exists. The helper uses TensorFlow
        # to read the original GPT-2 checkpoint files.
        from gpt_download import download_and_load_gpt2

        settings, params = download_and_load_gpt2(model_size="124M", models_dir=str(GPT2_DIR))
        config = make_gpt2_config(settings)
        model = GPTModel(config).to(device)
        load_weights_into_gpt(model, params)
        model.eval()

        torch.save(
            {
                "config": config.__dict__,
                "model_state_dict": model.state_dict(),
                "settings": settings,
                "model_name": "GPT-2 Small (124M)",
            },
            CONVERTED_CHECKPOINT,
        )
        print(f"Converted PyTorch checkpoint saved to {CONVERTED_CHECKPOINT}")

    tokenizer = get_tokenizer()
    token_ids = text_to_token_ids(args.prompt, tokenizer, device=device)
    if token_ids.size(1) > model.cfg.context_length:
        raise ValueError(
            f"Prompt has {token_ids.size(1)} tokens, but context length is {model.cfg.context_length}."
        )

    with torch.no_grad():
        output_ids = generate_text(
            model,
            token_ids,
            max_new_tokens=args.max_new_tokens,
            context_size=model.cfg.context_length,
            temperature=args.temperature,
            top_k=args.top_k,
            eos_id=tokenizer.eot_token,
        )

    print("\nPrompt:")
    print(args.prompt)
    print("\nGenerated text:")
    print(token_ids_to_text(output_ids, tokenizer))
    print("\nGPT-2 settings:")
    print(json.dumps(settings or model.cfg.__dict__, indent=2))


if __name__ == "__main__":
    main()
