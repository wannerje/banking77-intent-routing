"""Embeddings from a frozen transformer, cached on disk.

Two kinds, each with its own cache file:
    meanpool  one vector per message (masked mean of the token vectors)
    tokens    the token vectors themselves, for learnable pooling (see pooling.py)
"""

import functools
import json
import re
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer
from tqdm import tqdm

from banking77.benchmark import PeakMemory, Timer, environment_info
from banking77.pooling import mean_pool

MEANPOOL, TOKENS = "meanpool", "tokens"  # kinds of embeddings, part of the cache key


def slug(text):
    """Make a string safe for file names: 'google-bert/bert-large-cased' -> 'google-bert_bert-large-cased'."""
    return re.sub(r"[^A-Za-z0-9.\-]+", "_", text)


def cache_path(cache_dir, dataset_name, checkpoint, split_name, n_examples, shuffle_seed, kind=MEANPOOL):
    """e.g. embeddings_cache/banking77__google-bert_bert-large-cased__train__n1000__seed1234__meanpool.pt"""
    parts = [
        slug(dataset_name.split("/")[-1]),
        slug(checkpoint),
        split_name,
        f"n{n_examples}",
        f"seed{shuffle_seed}" if shuffle_seed is not None else "noshuffle",
        kind,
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


def compute_embeddings(split, checkpoint, device, batch_size=16, kind=MEANPOOL):
    """Embed all texts of a split.

    meanpool: masked mean pooling -> {"x": [N, hidden]}
    tokens:   the token vectors of every message, padding removed, concatenated in float16
              (half the disk and memory) -> {"tokens": [total_tokens, hidden], "lengths": [N]}
    """
    tokenizer, model = load_model(checkpoint, device)
    vectors, lengths = [], []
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

            if kind == TOKENS:
                # keep only the real tokens of each message (padding is on the right)
                for vecs, n in zip(token_vectors, inputs["attention_mask"].sum(dim=1).tolist()):
                    vectors.append(vecs[:n].half().cpu())
                    lengths.append(n)
                continue

            # masked mean pooling: one vector per message, ignoring padding
            vectors.append(mean_pool(token_vectors, inputs["attention_mask"]).cpu())
    if kind == TOKENS:
        return {"tokens": torch.cat(vectors, dim=0), "lengths": torch.tensor(lengths)}
    return {"x": torch.cat(vectors, dim=0)}


def load_or_compute(split, path, checkpoint, device, batch_size=16, kind=MEANPOOL):
    """Return (x, y) for a split, reading the cache file or creating it.

    meanpool: x is a [N, hidden] tensor.
    tokens:   x is a list of N tensors [length_i, hidden] (float16), one per message.
    """
    path = Path(path)
    if path.exists():
        print(f"Loading cached embeddings: {path}")
        data = torch.load(path)
    else:
        print(f"No cache found, computing: {path}")
        load_model(checkpoint, device)  # loaded before the timer: loading is not extraction
        with Timer(device) as timer, PeakMemory(device) as memory:
            embeddings = compute_embeddings(split, checkpoint, device, batch_size, kind)
        data = {
            **embeddings,
            "y": torch.tensor(split["label"]),
            "checkpoint": checkpoint,
            "pooling": kind,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, path)
        # how long the extraction took, next to the cache: part of the training cost of a frozen encoder
        extraction_path(path).write_text(json.dumps({
            "seconds": round(timer.seconds, 2),
            "n_examples": len(split),
            "batch_size": batch_size,
            "peak_memory": memory.result,
            "environment": environment_info(device),
        }, indent=2) + "\n")
        print(f"Saved embeddings to {path} ({timer.seconds:.1f}s)")
    if kind == TOKENS:
        return list(torch.split(data["tokens"], data["lengths"].tolist())), data["y"]
    return data["x"], data["y"]


def extraction_path(path):
    """embeddings_cache/x.pt -> embeddings_cache/x.extraction.json (time and memory of computing x.pt)."""
    return Path(path).with_suffix(".extraction.json")


def read_extraction(path):
    """What computing the cache file `path` cost (dict), or None for caches made before it was recorded."""
    info = extraction_path(path)
    return json.loads(info.read_text()) if info.exists() else None


def get_device():
    """cuda, mps (Apple Silicon) or cpu."""
    return torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )


def embed_dataset(dataset_name, checkpoint, device, num_train=None, seed=1234,
                  cache_dir="embeddings_cache", batch_size=16, kind=MEANPOOL):
    """Load a dataset and its (cached) embeddings.

    Returns train_x, train_y, test_x, test_y (on `device`) and the label names.
    x is a [N, hidden] tensor (meanpool) or a list of N [length_i, hidden] tensors (tokens).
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
    train_path = cache_path(cache_dir, dataset_name, checkpoint, "train", len(train), seed, kind)
    test_path = cache_path(cache_dir, dataset_name, checkpoint, "test", len(test), None, kind)
    train_x, train_y = load_or_compute(train, train_path, checkpoint, device, batch_size, kind)
    test_x, test_y = load_or_compute(test, test_path, checkpoint, device, batch_size, kind)
    return to_device(train_x, device), train_y.to(device), to_device(test_x, device), test_y.to(device), label_names


def to_device(x, device):
    """Move a tensor, or a list of tensors (in one transfer, not one per tensor), to `device`."""
    if isinstance(x, list):
        return list(torch.split(torch.cat(x).to(device), [len(t) for t in x]))
    return x.to(device)
