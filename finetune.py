"""
Fine-tune the encoder together with the pooling and the head, then evaluate on test. 
Same seed, data and head as the frozen baseline in train.py; 
the only change is that the encoder's weights are trained too. 
Uses more memory and is much slower than train.py, so a GPU is recommended

# train (encoder, vector attention pooling, head) and save model.
uv run finetune.py --pooling vector --save checkpoints/mean.pt
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

from banking77.classifier import build_classifier, error_analysis, stratified_split
from banking77.embeddings import get_device
from banking77.finetune import EncoderClassifier, fit, make_text_loader, predict_logits
from banking77.pooling import AttentionPooling

# config: what you change often is on the command line, the rest is here
TRAIN_BATCH_SIZE = 32   # as in train.py
EVAL_BATCH_SIZE = 128
WARMUP_FRACTION = 0.1   # share of the steps with a rising learning rate
MAX_GRAD_NORM = 1.0
RUNS_DIR = Path("runs")
# pooling and head of the frozen baselines (train.py MLP_DEFAULTS), kept as is; head_lr is
# their learning rate, used for the pooling and the head
HEAD_DEFAULTS = {
    "mean": {"hidden_size": 1024, "dropout": 0.58, "head_lr": 2.3e-4},
    "vector": {"hidden_size": 512, "dropout": 0.57, "head_lr": 2.8e-4, "attention_size": 512},
}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--pooling", choices=["mean", "vector"], default="mean",
                    help="tokens -> message vector: masked mean, or vector attention trained with the rest")
parser.add_argument("--dataset", default="PolyAI/banking77", help="HF dataset with train/test splits and text/label columns")
parser.add_argument("--checkpoint", default="google-bert/bert-large-cased", help="HF encoder")
parser.add_argument("--num-train", type=int, default=None, help="use only N training examples (default: all)")
parser.add_argument("--val-fraction", type=float, default=0.0,
                    help="share of train held out (stratified, same split as train.py) to choose settings: "
                         "the test set is then not evaluated; 0 (default) = train on all of it for "
                         "exactly --epochs, then evaluate on test")
parser.add_argument("--epochs", type=int, default=5,
                    help="chosen on a 10%% validation split of train (2e-5, 3e-5, 5e-5 tried)")
parser.add_argument("--lr", type=float, default=2e-5, help="encoder learning rate (peak), chosen on validation")
parser.add_argument("--head-lr", type=float, help="pooling and head learning rate (peak); default: the frozen baseline's")
parser.add_argument("--weight-decay", type=float, default=0.01, help="on weight matrices, encoder and head")
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--save", type=Path, help="save the trained model (state dict and config) to this file")
args = parser.parse_args()
head_config = HEAD_DEFAULTS[args.pooling]
if args.head_lr is None:
    args.head_lr = head_config["head_lr"]
use_val = args.val_fraction > 0

# make experiment reproducible
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

device = get_device()
print(f"Using device: {device}")

# data: train shuffled with the seed and cut as in train.py, so the messages are the same
dataset = load_dataset(args.dataset)
train = dataset["train"].shuffle(seed=args.seed)
if args.num_train is not None:
    train = train.select(range(args.num_train))
test = dataset["test"]
label_names = train.features["label"].names
num_classes = len(label_names)

full_y = torch.tensor(train["label"])
if use_val:
    train_x, train_y, val_x, val_y = stratified_split(list(train["text"]), full_y, args.val_fraction, args.seed)
else:
    train_x, train_y, val_x, val_y = list(train["text"]), full_y, None, None
n_val = len(val_y) if use_val else 0
print(f"Train: {len(train_y)} | Validation: {n_val} | Test: {len(test)}")

# head (then pooling) first, right after seeding, in the order of train.py: same initial weights
# as the frozen baseline's
hidden_size = AutoConfig.from_pretrained(args.checkpoint).hidden_size
head = build_classifier(hidden_size, num_classes, hidden_size=head_config["hidden_size"],
                        dropout=head_config["dropout"])
pooling = AttentionPooling(hidden_size, head_config["attention_size"]) if args.pooling == "vector" else None
print(f"Loading {args.checkpoint} ...")
tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
model = EncoderClassifier(AutoModel.from_pretrained(args.checkpoint), head, pooling).to(device)

# model size: everything is trained; "head" counts the pooling network too
total = sum(p.numel() for p in model.parameters())
head_params = total - sum(p.numel() for p in model.encoder.parameters())
parameters = {
    "total_params": total,
    "trainable_params": total,
    "head_params": head_params,
    "total_params_m": round(total / 1e6, 2),
    "trainable_params_m": round(total / 1e6, 2),
    "trainable_pct": 100.0,
}
print(f"Total parameters: {total / 1e6:.1f}M | Trainable: {total / 1e6:.1f}M (100%), of which head {head_params / 1e6:.2f}M")

# train for --epochs; with validation, report the best epoch to choose settings; test is used only once, after
best_epoch, best_val_acc, history = fit(
    model,
    make_text_loader(train_x, train_y.tolist(), tokenizer, TRAIN_BATCH_SIZE, device, shuffle=True, seed=args.seed),
    make_text_loader(val_x, val_y.tolist(), tokenizer, EVAL_BATCH_SIZE, device) if use_val else None,
    epochs=args.epochs, encoder_lr=args.lr, head_lr=args.head_lr, weight_decay=args.weight_decay,
    warmup_fraction=WARMUP_FRACTION, max_grad_norm=MAX_GRAD_NORM,
)
if use_val:
    # a tuning run: the test set is not touched
    print(f"\nBest epoch: {best_epoch} (val acc: {best_val_acc:.4f}); test not evaluated (tuning run)")
    test_loss = test_acc = errors = None
else:
    print(f"\nTrained {best_epoch} epochs on all of train (no validation)")
    test_loader = make_text_loader(list(test["text"]), list(test["label"]), tokenizer, EVAL_BATCH_SIZE, device)
    logits, labels = predict_logits(model, test_loader)
    test_loss = torch.nn.functional.cross_entropy(logits, labels).item()
    y_pred, y_true = logits.argmax(dim=1).cpu().numpy(), labels.cpu().numpy()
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

# save the run: config + metrics + history per epoch + error analysis
now = datetime.now()
run = {
    "timestamp": now.isoformat(timespec="seconds"),
    "config": {
        **vars(args),
        "save": str(args.save) if args.save else None,
        "approach": "finetune",
        **{k: v for k, v in head_config.items() if k != "head_lr"},
        "train_batch_size": TRAIN_BATCH_SIZE,
        "warmup_fraction": WARMUP_FRACTION,
        "max_grad_norm": MAX_GRAD_NORM,
        "device": str(device),
    },
    "metrics": {
        "best_epoch": best_epoch,
        "val_acc": best_val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "test_macro_f1": errors["macro_f1"] if errors else None,
        "n_train": len(train_y),
        "n_val": n_val,
        "n_test": len(test),
        "num_classes": num_classes,
    },
    "parameters": parameters,
    "history": history,
    "f1_per_class": errors["f1_per_class"] if errors else None,
    "top_confusions": errors["top_confusions"] if errors else None,
}
RUNS_DIR.mkdir(exist_ok=True)
run_path = RUNS_DIR / f"finetune-{now:%Y%m%d-%H%M%S}.json"
run_path.write_text(json.dumps(run, indent=2) + "\n")
print(f"Saved run: {run_path}")

if args.save:
    args.save.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": run["config"], "label_names": label_names}, args.save)
    print(f"Saved model: {args.save}")
