# Transformer-Based Next-Token Prediction

A word-level next-token prediction model built with PyTorch and a decoder-only Transformer using causal self-attention.

## Dataset

This project downloads the Kaggle **Million Headlines Dataset** using `kagglehub`:

- Dataset: [therohk/million-headlines](https://www.kaggle.com/datasets/therohk/million-headlines)
- Text column: `headline_text`
- The script uses the first 100 headlines for its demonstration run.

## Model

- Word-level tokenization
- Learned token and positional embeddings
- Causal scaled dot-product self-attention
- Transformer decoder blocks with Pre-LayerNorm and residual connections
- GELU feed-forward network
- Autoregressive greedy next-token generation

## Requirements

- Python 3.9+
- PyTorch
- pandas
- kagglehub

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The first run downloads the dataset through KaggleHub. The script trains for 80 epochs and prints sample next-token generations for prompts such as `police`, `council`, `new`, and `fire`.

A CUDA-enabled GPU is used automatically when available; otherwise, training runs on CPU.
