"""Classifiers trained on cached embeddings: an MLP (PyTorch) and a logistic regression (scikit-learn).

The PyTorch training loop works on DataLoaders, so the same code trains an MLP on message
vectors and an attention-pooling model (pooling.py) on variable-length token vectors.
"""

import copy

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from banking77.pooling import TokenDataset, pad_batch


def take(data, idx):
    """Rows `idx` (numpy indices) of a [N, ...] tensor, or items of a list of N tensors."""
    if isinstance(data, list):
        return [data[i] for i in idx]
    return data[torch.as_tensor(idx, device=data.device)]


def stratified_split(x, y, val_fraction, seed):
    """Split embeddings into train/validation, keeping class proportions.

    x is a [N, hidden] tensor or a list of N tensors (token vectors).
    """
    train_idx, val_idx = train_test_split(
        np.arange(len(y)),
        test_size=val_fraction,
        stratify=y.cpu().numpy(),
        random_state=seed,
    )
    return take(x, train_idx), take(y, train_idx), take(x, val_idx), take(y, val_idx)


def make_loader(x, y, batch_size, shuffle=False):
    """Batches of (inputs, labels).

    x a [N, hidden] tensor: inputs is a [batch, hidden] tensor.
    x a list of [length_i, hidden] tensors: inputs is (tokens, mask), padded per batch.
    """
    if isinstance(x, list):
        return DataLoader(TokenDataset(x, y), batch_size=batch_size, shuffle=shuffle, collate_fn=pad_batch)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


# ---------- MLP ----------

def build_classifier(input_size, num_classes, hidden_size=1024, dropout=0.5):
    return nn.Sequential(
        nn.Linear(input_size, hidden_size),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_size, num_classes),
    )


def head_num_parameters(approach, input_size, num_classes, hidden_size=None):
    """Trainable parameters of the classifier on top of the embeddings.

    mlp: two linear layers. logreg: one weight per (feature, class) plus one bias per class
    (the StandardScaler's mean and scale are statistics, not trained parameters).
    """
    if approach == "mlp":
        return input_size * hidden_size + hidden_size + hidden_size * num_classes + num_classes
    return input_size * num_classes + num_classes


def parameter_summary(encoder_params, head_params):
    """Total and trainable parameters, in millions and as a share of the total (the encoder is frozen)."""
    total = encoder_params + head_params
    return {
        "total_params": total,
        "trainable_params": head_params,
        "total_params_m": round(total / 1e6, 2),
        "trainable_params_m": round(head_params / 1e6, 3),
        "trainable_pct": round(100 * head_params / total, 3),
    }


def format_parameters(summary):
    return (
        f"Total parameters: {summary['total_params_m']:.1f}M | "
        f"Trainable: {summary['trainable_params_m']:.2f}M ({summary['trainable_pct']:.2f}%)"
    )


def accuracy_score(logits, labels):
    return (logits.argmax(dim=1) == labels).float().mean().item()


def predict_logits(classifier, loader):
    """Logits and labels over a whole loader, in its order."""
    classifier.eval()
    all_logits, all_labels = [], []
    with torch.inference_mode():
        for x, y in loader:
            all_logits.append(classifier(x))
            all_labels.append(y)
    return torch.cat(all_logits), torch.cat(all_labels)


def evaluate(classifier, loss_fn, loader):
    logits, y = predict_logits(classifier, loader)
    return loss_fn(logits, y).item(), accuracy_score(logits, y)


def fit(classifier, loader, val_loader, epochs, lr, weight_decay=0.0, verbose=True):
    """Train with cross-entropy, selecting the best epoch on validation (never on test).

    `loader` (shuffled) and `val_loader` come from make_loader. All trainable parameters of
    `classifier` are optimized together (for a PooledClassifier: pooling and head).
    Loads the best epoch's weights into `classifier` and returns
    (best_epoch, best_val_acc, history), where history has one dict per epoch.
    Without validation (val_loader is None) it trains for exactly `epochs` and keeps the last
    weights: returns (epochs, None, history).
    """
    # AdamW with weight_decay=0 is exactly Adam
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    best_val_acc, best_epoch, best_state = -1.0, None, None
    history = []
    for epoch in range(epochs):
        classifier.train()
        losses, accuracies = [], []
        for x, y in tqdm(loader, desc=f"Epoch {epoch + 1}", leave=False, disable=not verbose):
            logits = classifier(x)
            loss = loss_fn(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())
            accuracies.append(accuracy_score(logits, y))

        record = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "train_acc": float(np.mean(accuracies))}
        if val_loader is None:
            history.append(record)
            if verbose:
                print(f"Epoch {epoch + 1:2d} | train loss: {np.mean(losses):.4f} acc: {np.mean(accuracies):.4f}")
            continue

        val_loss, val_acc = evaluate(classifier, loss_fn, val_loader)
        history.append({**record, "val_loss": val_loss, "val_acc": val_acc})
        improved = val_acc > best_val_acc
        if improved:
            best_val_acc, best_epoch = val_acc, epoch + 1
            best_state = copy.deepcopy(classifier.state_dict())
        if verbose:
            print(
                f"Epoch {epoch + 1:2d} | "
                f"train loss: {np.mean(losses):.4f} acc: {np.mean(accuracies):.4f} | "
                f"val loss: {val_loss:.4f} acc: {val_acc:.4f}"
                + (" *" if improved else "")
            )

    if val_loader is None:
        return epochs, None, history
    classifier.load_state_dict(best_state)
    return best_epoch, best_val_acc, history


def predict(classifier, loader):
    """Predicted class index for each example of an (unshuffled) loader, as a numpy array."""
    logits, _ = predict_logits(classifier, loader)
    return logits.argmax(dim=1).cpu().numpy()


# ---------- logistic regression ----------

def make_logreg(C, seed=1234):
    return make_pipeline(
        StandardScaler(),  # BERT features have very different scales: needed to converge
        LogisticRegression(C=C, max_iter=2000, random_state=seed),
    )


def fit_logreg(train_x, train_y, val_x, val_y, Cs=(0.01, 0.1, 1.0, 10.0), seed=1234):
    """Logistic regression on standardized embeddings, picking C on validation (never on test).

    Inputs are numpy arrays. Returns (best_model, best_C, best_val_acc, history),
    where history has one dict per C tried.
    """
    best_model, best_C, best_val_acc = None, None, -1.0
    history = []
    for C in Cs:
        model = make_logreg(C, seed)
        model.fit(train_x, train_y)
        train_acc = float(model.score(train_x, train_y))
        val_acc = float(model.score(val_x, val_y))
        history.append({"C": C, "train_acc": train_acc, "val_acc": val_acc})
        improved = val_acc > best_val_acc
        if improved:
            best_model, best_C, best_val_acc = model, C, val_acc
        print(f"C {C:<6g} | train acc: {train_acc:.4f} | val acc: {val_acc:.4f}" + (" *" if improved else ""))
    return best_model, best_C, best_val_acc, history


# ---------- evaluation ----------

def error_analysis(y_true, y_pred, label_names, top_k=10):
    """Macro-F1, F1 per class and the most frequent (true -> predicted) mistakes."""
    labels = np.arange(len(label_names))
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    # confusion matrix without the diagonal: only the mistakes
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    np.fill_diagonal(cm, 0)
    true_idx, pred_idx = np.unravel_index(np.argsort(cm, axis=None)[::-1][:top_k], cm.shape)
    confusions = [
        {"true": label_names[t], "predicted": label_names[p], "count": int(cm[t, p])}
        for t, p in zip(true_idx, pred_idx)
        if cm[t, p] > 0
    ]

    return {
        "macro_f1": float(per_class.mean()),
        "f1_per_class": {name: float(f) for name, f in zip(label_names, per_class)},
        "top_confusions": confusions,
    }
