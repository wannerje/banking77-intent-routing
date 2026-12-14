"""Train an intent classifier on frozen transformer embeddings and evaluate it on test.

    uv run train.py
    uv run train.py --approach logreg --C 0.01
    uv run train.py --approach mlp --lr 5e-4 --hidden-size 512 --dropout 0.3 --epochs 20
    uv run train.py --checkpoint sentence-transformers/all-mpnet-base-v2

To find good values for these options, use tune.py first.
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from banking77.classifier import (
    build_classifier, error_analysis, evaluate, fit, fit_logreg, predict, stratified_split,
)
from banking77.embeddings import embed_dataset, get_device

# config: what you change often is on the command line, the rest is here
VAL_FRACTION = 0.1        # share of train held out for validation (stratified)
TRAIN_BATCH_SIZE = 32
EMB_BATCH_SIZE = 16
CACHE_DIR = Path("embeddings_cache")
RUNS_DIR = Path("runs")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--approach", choices=["mlp", "logreg"], default="mlp", help="classifier on top of the embeddings")
parser.add_argument("--dataset", default="PolyAI/banking77", help="HF dataset with train/test splits and text/label columns")
parser.add_argument("--checkpoint", default="google-bert/bert-large-cased", help="HF encoder")
parser.add_argument("--num-train", type=int, default=None, help="use only N training examples (default: all)")
parser.add_argument("--seed", type=int, default=1234)
mlp_args = parser.add_argument_group("mlp")
mlp_args.add_argument("--epochs", type=int, default=10, help="max epochs; the best one is chosen on validation")
mlp_args.add_argument("--lr", type=float, default=1e-3)
mlp_args.add_argument("--hidden-size", type=int, default=1024)
mlp_args.add_argument("--dropout", type=float, default=0.5)
mlp_args.add_argument("--weight-decay", type=float, default=0.0)
logreg_args = parser.add_argument_group("logreg")
logreg_args.add_argument("--C", type=float, default=None,
                         help="regularization strength (default: pick from 0.01, 0.1, 1, 10 on validation)")
args = parser.parse_args()

# make experiment reproducible
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

device = get_device()
print(f"Using device: {device}")

# dataset + embeddings, cached on disk
full_x, full_y, test_x, test_y, label_names = embed_dataset(
    args.dataset, args.checkpoint, device,
    num_train=args.num_train, seed=args.seed, cache_dir=CACHE_DIR, batch_size=EMB_BATCH_SIZE,
)
num_classes = len(label_names)

# stratified train/validation split, done on the cached embeddings
train_x, train_y, val_x, val_y = stratified_split(full_x, full_y, VAL_FRACTION, args.seed)
print(f"Train: {len(train_y)} | Validation: {len(val_y)} | Test: {len(test_y)}")

# train the classifier, choosing its setting on validation; the test set is used only once, after
y_true = test_y.cpu().numpy()
if args.approach == "mlp":
    # MLP: pick the best epoch
    classifier = build_classifier(
        full_x.shape[1], num_classes, hidden_size=args.hidden_size, dropout=args.dropout,
    ).to(device)
    best_epoch, best_val_acc, history = fit(
        classifier, train_x, train_y, val_x, val_y,
        epochs=args.epochs, lr=args.lr, batch_size=TRAIN_BATCH_SIZE, weight_decay=args.weight_decay,
    )
    test_loss, _ = evaluate(classifier, nn.CrossEntropyLoss(), test_x, test_y)
    y_pred = predict(classifier, test_x)
    selected = {"best_epoch": best_epoch, "test_loss": test_loss}
    print(f"\nBest epoch: {best_epoch} (val acc: {best_val_acc:.4f})")
else:
    # logistic regression: a fixed C, or pick C on validation (scikit-learn, on CPU)
    Cs = (args.C,) if args.C is not None else (0.01, 0.1, 1.0, 10.0)
    model, best_C, best_val_acc, history = fit_logreg(
        train_x.cpu().numpy(), train_y.cpu().numpy(),
        val_x.cpu().numpy(), val_y.cpu().numpy(),
        Cs=Cs, seed=args.seed,
    )
    y_pred = model.predict(test_x.cpu().numpy())
    selected = {"best_C": best_C}
    print(f"\nC: {best_C} (val acc: {best_val_acc:.4f})")

test_acc = float((y_pred == y_true).mean())
errors = error_analysis(y_true, y_pred, label_names)
print(f"Test acc: {test_acc:.4f} | Test macro-F1: {errors['macro_f1']:.4f}")

worst = sorted(errors["f1_per_class"].items(), key=lambda item: item[1])[:5]
print("\nWorst classes (F1):")
for name, f1 in worst:
    print(f"  {f1:.3f}  {name}")
print("\nMost frequent mistakes (true -> predicted):")
for c in errors["top_confusions"]:
    print(f"  {c['count']:3d}  {c['true']} -> {c['predicted']}")

# save the run: config + metrics + history (per epoch or per C) + error analysis
now = datetime.now()
run = {
    "timestamp": now.isoformat(timespec="seconds"),
    "config": {
        **vars(args),
        "val_fraction": VAL_FRACTION,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "device": str(device),
    },
    "metrics": {
        **selected,
        "val_acc": best_val_acc,
        "test_acc": test_acc,
        "test_macro_f1": errors["macro_f1"],
        "n_train": len(train_y),
        "n_val": len(val_y),
        "n_test": len(test_y),
        "num_classes": num_classes,
    },
    "history": history,
    "f1_per_class": errors["f1_per_class"],
    "top_confusions": errors["top_confusions"],
}
RUNS_DIR.mkdir(exist_ok=True)
run_path = RUNS_DIR / f"{now:%Y%m%d-%H%M%S}.json"
run_path.write_text(json.dumps(run, indent=2) + "\n")
print(f"Saved run: {run_path}")
