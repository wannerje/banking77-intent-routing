"""Sentence embeddings from a frozen transformer, cached on disk."""

import functools
import re
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer
from tqdm import tqdm

POOLING = "meanpool"  # part of the cache key


def slug(text):
    """Make a string safe for file names: 'google-bert/bert-large-cased' -> 'google-bert_bert-large-cased'."""
    return re.sub(r"[^A-Za-z0-9.\-]+", "_", text)


def cache_path(cache_dir, dataset_name, checkpoint, split_name, n_examples, shuffle_seed):
    """e.g. embeddings_cache/banking77__google-bert_bert-large-cased__train__n1000__seed1234__meanpool.pt"""
    parts = [
        slug(dataset_name.split("/")[-1]),
        slug(checkpoint),
        split_name,
        f"n{n_examples}",
        f"seed{shuffle_seed}" if shuffle_seed is not None else "noshuffle",
        POOLING,
    ]
    return Path(cache_dir) / ("__".join(parts) + ".pt")


@functools.cache  # loaded at most once, and only if some split is not cached
def load_model(checkpoint, device):
    print(f"Loading {checkpoint} ...")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModel.from_pretrained(checkpoint).to(device)
    model.requires_grad_(False)  # freeze the weights
    model.eval()                 # evaluation mode, no dropout
    return tokenizer, model


@functools.cache
def encoder_num_parameters(checkpoint):
    """Parameters of the encoder, counted without loading its weights (built on the meta device)."""
    config = AutoConfig.from_pretrained(checkpoint)
    with torch.device("meta"):
        model = AutoModel.from_config(config)
    return sum(p.numel() for p in model.parameters())


def compute_embeddings(split, checkpoint, device, batch_size=16):
    """Embed all texts of a split with masked mean pooling -> [N, hidden]."""
    tokenizer, model = load_model(checkpoint, device)
    vectors = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(split), batch_size), desc="Embedding"):
            batch = split[start:start + batch_size]
            inputs = tokenizer(
                batch["text"],
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)

            # one vector per token: [batch, seq_len, hidden]
            token_vectors = model(**inputs).last_hidden_state

            # masked mean pooling: one vector per message, ignoring padding
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            message_vectors = (token_vectors * mask).sum(dim=1) / mask.sum(dim=1)
            vectors.append(message_vectors.cpu())
    return torch.cat(vectors, dim=0)


def load_or_compute(split, path, checkpoint, device, batch_size=16):
    """Return (x, y) for a split, reading the cache file or creating it."""
    path = Path(path)
    if path.exists():
        print(f"Loading cached embeddings: {path}")
        data = torch.load(path)
    else:
        print(f"No cache found, computing: {path}")
        data = {
            "x": compute_embeddings(split, checkpoint, device, batch_size),
            "y": torch.tensor(split["label"]),
            "checkpoint": checkpoint,
            "pooling": POOLING,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, path)
        print(f"Saved embeddings to {path}")
    return data["x"], data["y"]


def get_device():
    """cuda, mps (Apple Silicon) or cpu."""
    return torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )


def embed_dataset(dataset_name, checkpoint, device, num_train=None, seed=1234,
                  cache_dir="embeddings_cache", batch_size=16):
    """Load a dataset and its (cached) embeddings.

    Returns train_x, train_y, test_x, test_y (on `device`) and the label names.
    Train is shuffled with `seed` and optionally cut to `num_train` examples.
    """
    dataset = load_dataset(dataset_name)
    train = dataset["train"].shuffle(seed=seed)
    if num_train is not None:
        train = train.select(range(num_train))
    test = dataset["test"]
    label_names = train.features["label"].names
    print(f"Train examples: {len(train)} | Test examples: {len(test)}")
    print(f"Distinct classes in train subset: {len(set(train['label']))}/{len(label_names)}")

    # the model is loaded only if a split is missing from the cache
    train_path = cache_path(cache_dir, dataset_name, checkpoint, "train", len(train), seed)
    test_path = cache_path(cache_dir, dataset_name, checkpoint, "test", len(test), None)
    train_x, train_y = load_or_compute(train, train_path, checkpoint, device, batch_size)
    test_x, test_y = load_or_compute(test, test_path, checkpoint, device, batch_size)
    return train_x.to(device), train_y.to(device), test_x.to(device), test_y.to(device), label_names
