"""Train an intent classifier on frozen transformer embeddings and evaluate it on test.

    uv run train.py
    uv run train.py --approach logreg
    uv run train.py --pooling vector   # learnable vector attention pooling instead of mean pooling (MLP only)
    uv run train.py --checkpoint sentence-transformers/all-mpnet-base-v2
    uv run train.py --val-fraction 0.1 --epochs 60   # hold out 10% and pick the best epoch on it

The defaults are the settings used for the results in the README.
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
    build_classifier, error_analysis, evaluate, fit, fit_logreg, format_parameters, head_num_parameters,
    make_loader, make_logreg, parameter_summary, predict, stratified_split,
)
from banking77.embeddings import MEANPOOL, TOKENS, embed_dataset, encoder_num_parameters, get_device
from banking77.pooling import AttentionPooling, PooledClassifier, attention_num_parameters

# config: what you change often is on the command line, the rest is here
TRAIN_BATCH_SIZE = 32
EVAL_BATCH_SIZE = 256
EMB_BATCH_SIZE = 16
CACHE_DIR = Path("embeddings_cache")
RUNS_DIR = Path("runs")
# MLP defaults per pooling, chosen with cross-validation on train (tune.py); they reproduce the README
MLP_DEFAULTS = {
    "mean": {"epochs": 45, "lr": 2.3e-4, "hidden_size": 1024, "dropout": 0.58, "weight_decay": 1e-5},
    "vector": {"epochs": 35, "lr": 2.8e-4, "hidden_size": 512, "dropout": 0.57, "weight_decay": 1e-5,
               "attention_size": 512},
}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--approach", choices=["mlp", "logreg"], default="mlp", help="classifier on top of the embeddings")
parser.add_argument("--pooling", choices=["mean", "vector"], default="mean",
                    help="tokens -> message vector: mean (fixed, cached), or vector attention "
                         "trained jointly with the MLP")
parser.add_argument("--dataset", default="PolyAI/banking77", help="HF dataset with train/test splits and text/label columns")
parser.add_argument("--checkpoint", default="google-bert/bert-large-cased", help="HF encoder")
parser.add_argument("--num-train", type=int, default=None, help="use only N training examples (default: all)")
parser.add_argument("--val-fraction", type=float, default=0.0,
                    help="share of train held out (stratified) to choose the best epoch; "
                         "0 (default) = train on all of it, the MLP for exactly --epochs")
parser.add_argument("--seed", type=int, default=1234)
mlp_args = parser.add_argument_group("mlp (defaults depend on --pooling: see MLP_DEFAULTS)")
mlp_args.add_argument("--epochs", type=int, help="number of epochs (fixed, chosen with cross-validation on train); "
                      "with --val-fraction > 0, the max and the best one is chosen on validation")
mlp_args.add_argument("--lr", type=float)
mlp_args.add_argument("--hidden-size", type=int)
mlp_args.add_argument("--dropout", type=float)
mlp_args.add_argument("--weight-decay", type=float)
mlp_args.add_argument("--attention-size", type=int, help="hidden size of the attention-pooling MLP (vector only)")
logreg_args = parser.add_argument_group("logreg")
logreg_args.add_argument("--C", type=float, default=0.0316, help="inverse regularization strength")
args = parser.parse_args()
for name, value in MLP_DEFAULTS[args.pooling].items():
    if getattr(args, name) is None:
        setattr(args, name, value)
attention = args.pooling != "mean"
if attention and args.approach != "mlp":
    parser.error("attention pooling is trained jointly with the classifier: use it with --approach mlp")

# make experiment reproducible
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

device = get_device()
print(f"Using device: {device}")

# dataset + embeddings, cached on disk: message vectors (mean pooling) or token vectors (attention)
full_x, full_y, test_x, test_y, label_names = embed_dataset(
    args.dataset, args.checkpoint, device,
    num_train=args.num_train, seed=args.seed, cache_dir=CACHE_DIR, batch_size=EMB_BATCH_SIZE,
    kind=TOKENS if attention else MEANPOOL,
)
num_classes = len(label_names)
hidden_size = full_x[0].shape[-1]

# stratified train/validation split, done on the cached embeddings; or no validation at all
use_val = args.val_fraction > 0
if use_val:
    train_x, train_y, val_x, val_y = stratified_split(full_x, full_y, args.val_fraction, args.seed)
else:
    train_x, train_y, val_x, val_y = full_x, full_y, None, None
n_val = len(val_y) if use_val else 0
print(f"Train: {len(train_y)} | Validation: {n_val} | Test: {len(test_y)}")

# model size: frozen encoder + trainable pooling (attention only) and classifier
trainable = head_num_parameters(args.approach, hidden_size, num_classes, args.hidden_size)
if attention:
    trainable += attention_num_parameters(hidden_size, args.attention_size)
parameters = parameter_summary(encoder_num_parameters(args.checkpoint), trainable)
print(format_parameters(parameters))

# train the classifier, choosing its setting on validation; the test set is used only once, after
y_true = test_y.cpu().numpy()
if args.approach == "mlp":
    # MLP (with attention pooling in front of it, trained jointly): pick the best epoch
    classifier = build_classifier(hidden_size, num_classes, hidden_size=args.hidden_size, dropout=args.dropout)
    if attention:
        pooling = AttentionPooling(hidden_size, attention_size=args.attention_size)
        classifier = PooledClassifier(pooling, classifier)
    classifier = classifier.to(device)
    assert sum(p.numel() for p in classifier.parameters()) == trainable
    best_epoch, best_val_acc, history = fit(
        classifier,
        make_loader(train_x, train_y, TRAIN_BATCH_SIZE, shuffle=True),
        make_loader(val_x, val_y, EVAL_BATCH_SIZE) if use_val else None,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
    )
    test_loader = make_loader(test_x, test_y, EVAL_BATCH_SIZE)
    test_loss, _ = evaluate(classifier, nn.CrossEntropyLoss(), test_loader)
    y_pred = predict(classifier, test_loader)
    selected = {"best_epoch": best_epoch, "test_loss": test_loss}
    if use_val:
        print(f"\nBest epoch: {best_epoch} (val acc: {best_val_acc:.4f})")
    else:
        print(f"\nTrained {best_epoch} epochs on all of train (no validation)")
elif use_val:
    # logistic regression with a fixed C (scikit-learn, on CPU)
    model, best_C, best_val_acc, history = fit_logreg(
        train_x.cpu().numpy(), train_y.cpu().numpy(),
        val_x.cpu().numpy(), val_y.cpu().numpy(),
        Cs=(args.C,), seed=args.seed,
    )
    y_pred = model.predict(test_x.cpu().numpy())
    selected = {"best_C": best_C}
    print(f"\nC: {best_C} (val acc: {best_val_acc:.4f})")
else:
    # logistic regression on all of train, no validation
    model = make_logreg(args.C, args.seed).fit(train_x.cpu().numpy(), train_y.cpu().numpy())
    best_val_acc = None
    history = [{"C": args.C, "train_acc": float(model.score(train_x.cpu().numpy(), train_y.cpu().numpy()))}]
    y_pred = model.predict(test_x.cpu().numpy())
    selected = {"best_C": args.C}
    print(f"\nC: {args.C} (no validation)")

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
        "train_batch_size": TRAIN_BATCH_SIZE,
        "embeddings": TOKENS if attention else MEANPOOL,
        "device": str(device),
    },
    "metrics": {
        **selected,
        "val_acc": best_val_acc,
        "test_acc": test_acc,
        "test_macro_f1": errors["macro_f1"],
        "n_train": len(train_y),
        "n_val": n_val,
        "n_test": len(test_y),
        "num_classes": num_classes,
    },
    "parameters": parameters,
    "history": history,
    "f1_per_class": errors["f1_per_class"],
    "top_confusions": errors["top_confusions"],
}
RUNS_DIR.mkdir(exist_ok=True)
run_path = RUNS_DIR / f"{now:%Y%m%d-%H%M%S}.json"
run_path.write_text(json.dumps(run, indent=2) + "\n")
print(f"Saved run: {run_path}")
