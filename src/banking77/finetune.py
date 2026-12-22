"""Fine-tuning: the encoder is trained together with the pooling and the classification head.

Same pooling and head as the frozen baselines (masked mean pooling or vector attention pooling,
then the MLP of classifier.py), so the only difference is that the encoder's weights are trained too.
Messages are tokenized on the fly and padded per batch.
"""

import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from banking77.pooling import last_token_pool, mean_pool


class EncoderClassifier(nn.Module):
    """Encoder -> pooling -> head.

    pooling is "mean" for masked mean pooling, "last" for the last real token (both without parameters),
    or a module taking
    (tokens [batch, seq_len, hidden], mask [batch, seq_len] bool) and returning [batch, hidden],
    such as AttentionPooling. Takes a batch of tokenizer outputs (input_ids, attention_mask, ...
    each [batch, seq_len]) and returns logits [batch, num_classes].

    An encoder loaded in a 16-bit dtype (bfloat16, for large models) runs under autocast in that
    dtype, so float32 LoRA weights are cast on the fly; its token vectors are cast back to float32,
    and the pooling and head always run in float32. A float32 encoder runs without autocast.
    """

    def __init__(self, encoder, head, pooling="mean"):
        super().__init__()
        self.encoder = encoder
        self.pooling = pooling
        self.head = head
        dtype = next(encoder.parameters()).dtype
        self.autocast_dtype = None if dtype == torch.float32 else dtype

    def forward(self, inputs):
        with torch.autocast(inputs["input_ids"].device.type, dtype=self.autocast_dtype,
                            enabled=self.autocast_dtype is not None):
            token_vectors = self.encoder(**inputs).last_hidden_state  # [batch, seq_len, hidden]
        token_vectors = token_vectors.float()  # no-op for a float32 encoder
        mask = inputs["attention_mask"]
        if self.pooling == "mean":
            message_vectors = mean_pool(token_vectors, mask)
        elif self.pooling == "last":
            message_vectors = last_token_pool(token_vectors, mask)
        else:
            message_vectors = self.pooling(token_vectors, mask.bool())
        return self.head(message_vectors)


def make_text_loader(texts, labels, tokenizer, batch_size, device, shuffle=False, seed=None):
    """Batches of (tokenizer outputs on `device`, labels [batch] on `device`), padded to the longest message.

    texts is a list of N strings, labels a list of N ints. With shuffle, the order is drawn
    from a generator seeded with `seed`, so it does not depend on other uses of the global RNG.
    """
    def collate(examples):
        batch_texts, batch_labels = zip(*examples)
        # padded to a multiple of 8: fewer distinct shapes, so the GPU allocator reuses its memory
        inputs = tokenizer(list(batch_texts), padding=True, pad_to_multiple_of=8, truncation=True,
                           return_tensors="pt")
        return inputs.to(device), torch.tensor(batch_labels, device=device)

    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(list(zip(texts, labels)), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate, generator=generator)


def make_optimizer(model, encoder_lr, head_lr, weight_decay):
    """AdamW with one learning rate for the encoder and one for the rest (pooling and head).

    Only parameters with requires_grad are optimized: with LoRA, encoder_lr is the adapters'.
    Weight decay applies to weight matrices only, not to biases and LayerNorm (the usual BERT setup).
    """
    encoder_params = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder_params}
    other_params = [p for p in model.parameters() if id(p) not in encoder_ids]
    groups = []
    for params, lr in ((encoder_params, encoder_lr), (other_params, head_lr)):
        params = [p for p in params if p.requires_grad]
        decay = [p for p in params if p.ndim >= 2]
        no_decay = [p for p in params if p.ndim < 2]
        groups += [
            {"params": decay, "lr": lr, "weight_decay": weight_decay},
            {"params": no_decay, "lr": lr, "weight_decay": 0.0},
        ]
    return torch.optim.AdamW(groups)


def predict_logits(model, loader):
    """Logits [N, num_classes] and labels [N] over a whole loader, in its order."""
    model.eval()
    all_logits, all_labels = [], []
    with torch.inference_mode():
        for inputs, y in loader:
            all_logits.append(model(inputs))
            all_labels.append(y)
    return torch.cat(all_logits), torch.cat(all_labels)


def evaluate(model, loader):
    """(cross-entropy loss, accuracy) over a loader."""
    logits, y = predict_logits(model, loader)
    loss = nn.functional.cross_entropy(logits, y).item()
    return loss, (logits.argmax(dim=1) == y).float().mean().item()


def free_cache(device):
    """Give the memory cached by the GPU allocator back to the system (no-op on CPU)."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def gpu_memory_gb(device):
    """Memory currently held by the GPU allocator, in GB (None on CPU)."""
    if device.type == "cuda":
        return torch.cuda.memory_reserved() / 1e9
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    return None


def fit(model, loader, val_loader, epochs, encoder_lr, head_lr, weight_decay=0.01,
        warmup_fraction=0.1, max_grad_norm=1.0, log_every=50):
    """Train encoder and head with cross-entropy: AdamW, linear warmup then linear decay to 0.

    Always trains for exactly `epochs` and keeps the last weights. With val_loader, it also
    measures validation accuracy after each epoch to choose settings (never on test) and returns
    (best_epoch, best_val_acc, history); the best epoch's weights are not kept (a copy of the
    encoder would cost 1.3 GB). Without validation it returns (epochs, None, history).
    Trains whatever has requires_grad: the whole encoder, or only its LoRA adapters.
    history has one dict per epoch. Prints progress every `log_every` steps.
    """
    device = next(model.parameters()).device
    optimizer = make_optimizer(model, encoder_lr, head_lr, weight_decay)
    total_steps = epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(warmup_fraction * total_steps), total_steps)
    loss_fn = nn.CrossEntropyLoss()

    best_val_acc, best_epoch = -1.0, None
    history = []
    for epoch in range(epochs):
        model.train()
        losses, accuracies = [], []
        start = time.time()
        for step, (inputs, y) in enumerate(tqdm(loader, desc=f"Epoch {epoch + 1}", leave=False), 1):
            logits = model(inputs)
            loss = loss_fn(logits, y)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()

            losses.append(loss.item())
            accuracies.append((logits.argmax(dim=1) == y).float().mean().item())
            if log_every and step % log_every == 0:
                print(f"  step {step}/{len(loader)} | loss {np.mean(losses[-log_every:]):.4f} | "
                      f"{(time.time() - start) / step:.2f} s/step | gpu mem {gpu_memory_gb(device) or 0:.1f} GB",
                      flush=True)

        free_cache(device)
        record = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "train_acc": float(np.mean(accuracies)),
                  "epoch_seconds": round(time.time() - start, 1)}
        line = f"Epoch {epoch + 1:2d} | train loss: {record['train_loss']:.4f} acc: {record['train_acc']:.4f}"
        if val_loader is None:
            history.append(record)
            print(line, flush=True)
            continue

        val_loss, val_acc = evaluate(model, val_loader)
        free_cache(device)
        history.append({**record, "val_loss": val_loss, "val_acc": val_acc})
        improved = val_acc > best_val_acc
        if improved:
            best_val_acc, best_epoch = val_acc, epoch + 1
        print(f"{line} | val loss: {val_loss:.4f} acc: {val_acc:.4f}" + (" *" if improved else ""), flush=True)

    if val_loader is None:
        return epochs, None, history
    return best_epoch, best_val_acc, history
