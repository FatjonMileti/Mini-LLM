# Mini-LLM

An educational, from-scratch implementation of a GPT-style language model in PyTorch, inspired by Sebastian Raschka's book [*Build a Large Language Model (From Scratch)*](https://github.com/rasbt/LLMs-from-scratch).

The goal of this project is to understand the building blocks behind a decoder-only Transformer: tokenization, embeddings, causal self-attention, Transformer blocks, next-token prediction, training, text generation, and loading pretrained GPT-2 weights.

> **Educational project:** the small model trained by `train.py` is intended to demonstrate the training process. It is not a production-ready assistant and should not be expected to generate high-quality text.

## Contents

- [Features](#features)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Train a small GPT model](#train-a-small-gpt-model)
- [Generate text from a trained checkpoint](#generate-text-from-a-trained-checkpoint)
- [Load pretrained GPT-2 weights](#load-pretrained-gpt-2-weights)
- [How it works](#how-it-works)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [References](#references)

## Features

- GPT-style decoder-only Transformer implemented with PyTorch.
- GPT-2 tokenizer using [`tiktoken`](https://github.com/openai/tiktoken).
- Sliding-window dataset for next-token prediction.
- Multi-head causal self-attention with a causal mask.
- Token and positional embeddings.
- Transformer blocks with layer normalization, residual connections, and feed-forward layers.
- Training and validation loss tracking.
- Text generation with greedy decoding or sampling, temperature, and optional top-k filtering.
- Checkpoint saving and reloading.
- Optional conversion of pretrained GPT-2 Small (124M) weights into the custom model implementation.

## Project structure

```text
Mini-LLM/
├── model.py                 # GPT architecture, dataset, tokenizer helpers, generation
├── train.py                 # Training/evaluation loop and checkpoint saving
├── load_gpt2_weights.py     # Loads GPT-2 Small weights into the custom model
├── the-verdict.txt          # Example training corpus; downloaded by train.py if absent
├── gpt_checkpoint.pt        # Checkpoint created by train.py
├── gpt2/                    # Original GPT-2 checkpoint files downloaded by the helper
└── gpt2-124M-pytorch.pt     # Converted GPT-2 checkpoint
```

Generated data and checkpoint files are created when you run the scripts; they may not exist in a fresh clone. Jupyter notebooks are not required for the workflows documented here.

## Requirements

- Python 3.10 or newer recommended.
- PyTorch.
- `tiktoken`.
- `matplotlib` for the optional loss plot.
- For the GPT-2 weight-conversion workflow, additional packages are needed to read the original checkpoint.

Install the dependencies for training:

```bash
python -m pip install torch tiktoken matplotlib
```

For loading the original GPT-2 checkpoint using the conversion script:

```bash
python -m pip install numpy requests tqdm tensorflow
```

Depending on your Python version and platform, installing TensorFlow may require choosing a compatible Python environment. The GPT-2 checkpoint download is optional; you can train the small educational model without TensorFlow.

## Quick start

Clone the repository and enter its directory:

```bash
git clone https://github.com/FatjonMileti/Mini-LLM.git
cd Mini-LLM
```

Install the training dependencies:

```bash
python -m pip install torch tiktoken matplotlib
```

Then choose one of the workflows below.

## Train a small GPT model

Run:

```bash
python train.py
```

If `the-verdict.txt` is not present, the script downloads the example text corpus used in Raschka's book. The script then:

1. Splits the text into training and validation portions.
2. Tokenizes the text with the GPT-2 tokenizer.
3. Builds batches of input token sequences and their next-token targets.
4. Trains a small GPT model using cross-entropy loss and AdamW.
5. Reports training and validation loss.
6. Generates a sample after each epoch.
7. Saves a checkpoint to `gpt_checkpoint.pt`.
8. Saves a loss graph to `loss-plot.png` when Matplotlib is installed.

The default training configuration is intentionally small so the code is easier to explore. The corpus is also small, so the resulting model is a learning demonstration rather than a capable general-purpose language model.

### Checkpoint contents

The training checkpoint stores the model's `state_dict` and configuration. Keep the configuration with the weights so the model can be recreated with matching dimensions when loading it later.

## Generate text from a trained checkpoint

The `model.py` module provides `GPTModel`, `get_tokenizer`, `text_to_token_ids`, `token_ids_to_text`, and `generate_text`. To use `gpt_checkpoint.pt` later, recreate the model from the saved configuration, load its state dictionary, switch to evaluation mode, and pass a tokenized prompt to `generate_text`.

A minimal example:

```python
import torch

from model import (
    GPTConfig,
    GPTModel,
    get_tokenizer,
    text_to_token_ids,
    token_ids_to_text,
    generate_text,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(
    "gpt_checkpoint.pt",
    map_location=device,
    weights_only=True,
)

config = GPTConfig(**checkpoint["config"])
model = GPTModel(config).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

tokenizer = get_tokenizer()
prompt = "Every effort moves you"
input_ids = text_to_token_ids(prompt, tokenizer, device=device)

with torch.no_grad():
    output_ids = generate_text(
        model,
        input_ids,
        max_new_tokens=50,
        context_size=config.context_length,
        temperature=0.8,
        top_k=25,
    )

print(token_ids_to_text(output_ids, tokenizer))
```

This loads the model trained by `train.py`, which starts from randomly initialized weights. It is different from loading pretrained GPT-2 weights.

## Load pretrained GPT-2 weights

`load_gpt2_weights.py` follows the weight-mapping approach from Raschka's book to load the original **GPT-2 Small (124M)** parameters into the custom model classes.

Install the additional dependencies:

```bash
python -m pip install numpy requests tqdm tensorflow
```

Run the conversion and generation workflow:

```bash
python load_gpt2_weights.py
```

On the first run, the script downloads Raschka's GPT-2 checkpoint helper and the GPT-2 Small checkpoint files, maps the pretrained parameters into the model, saves a converted checkpoint named `gpt2-124M-pytorch.pt`, and generates a sample.

After the converted checkpoint has been created, you can reuse it without downloading and converting the original checkpoint again:

```bash
python load_gpt2_weights.py --from-cache
```

Try a different prompt and generation settings:

```bash
python load_gpt2_weights.py \
  --from-cache \
  --prompt "Artificial intelligence is" \
  --max-new-tokens 50 \
  --temperature 0.8 \
  --top-k 40
```

The first download requires an internet connection and several hundred megabytes of disk space; additional space is needed for the converted checkpoint. The original GPT-2 files and converted weights are generated artifacts and should generally not be committed to Git.

### GPT-2 Small configuration

The conversion script builds a model matching GPT-2 Small's main architecture:

| Parameter | Value |
|---|---:|
| Vocabulary size | 50,257 |
| Context length | 1,024 tokens |
| Embedding dimension | 768 |
| Transformer layers | 12 |
| Attention heads | 12 |
| Q/K/V projection bias | Enabled |
| Dropout for inference | 0.0 |

Pretrained weights are architecture-specific. The small configuration used by `train.py` is not compatible with GPT-2 Small weights. The conversion script creates the matching GPT-2 configuration and maps the parameters, including splitting GPT-2's combined query/key/value projections into the separate projections used by this implementation.

## How it works

The main flow is:

```text
Raw text
   │
   ▼
GPT-2 tokenizer (tiktoken)
   │
   ▼
Token IDs ──► Sliding-window input/target batches
                         │
                         ▼
              Token + position embeddings
                         │
                         ▼
              Transformer blocks
              ├─ Layer normalization
              ├─ Causal multi-head attention
              ├─ Residual connection
              ├─ Feed-forward network
              └─ Residual connection
                         │
                         ▼
                  Final normalization
                         │
                         ▼
                  Vocabulary logits
                         │
                         ▼
             Next-token loss / generation
```

During training, each input token sequence is paired with a target sequence shifted one token to the right. The model learns to predict the next token at every position using cross-entropy loss. The causal attention mask prevents a position from attending to future tokens.

During generation, the model repeatedly predicts the next token and appends it to the prompt. Temperature and top-k can control sampling behavior.

## Configuration

`GPTConfig` in `model.py` controls the architecture:

| Field | Purpose |
|---|---|
| `vocab_size` | Number of token IDs the model can represent. |
| `context_length` | Maximum number of input tokens processed at once. |
| `emb_dim` | Embedding and hidden-state dimension. |
| `n_heads` | Number of attention heads. Must divide `emb_dim` evenly. |
| `n_layers` | Number of Transformer blocks. |
| `drop_rate` | Dropout probability used during training. |
| `qkv_bias` | Whether query, key, and value projections use bias parameters. |

Generation settings such as `max_new_tokens`, `temperature`, and `top_k` affect decoding, not the learned model weights.

## Limitations

- The default model trained by `train.py` is small and uses a short example corpus.
- Training from scratch does not automatically produce a helpful conversational assistant.
- GPT-2 is a base language model, not an instruction-tuned assistant; it primarily continues text rather than reliably following instructions.
- Loading pretrained weights requires the custom implementation to match the checkpoint architecture and parameter layout.
- Results and training speed depend on hardware, Python/PyTorch versions, and configuration.

## References

- Sebastian Raschka, [*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch).
- Raschka's companion repository: [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch).
- Original GPT-2 model files and model card: [openai-community/gpt2](https://huggingface.co/openai-community/gpt2).
- [PyTorch documentation](https://pytorch.org/docs/stable/index.html).
- [`tiktoken`](https://github.com/openai/tiktoken).

## License

Check the repository's existing license and the licenses/terms associated with any pretrained model files before redistributing code, weights, or derived artifacts.
