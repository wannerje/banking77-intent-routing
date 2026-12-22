"""
Fine-tune the encoder together with the pooling and the head, then evaluate on test.
Same seed, data and head as the frozen baseline in train.py;
the only change is that the encoder's weights are trained too: all of them, or with
--lora-rank only low-rank adapters on its linear layers (the rest stays frozen).
Uses more memory and is much slower than train.py, so a GPU is recommended.

    uv run finetune.py --pooling vector --save checkpoints/vector.pt
    uv run finetune.py --checkpoint microsoft/deberta-v3-large --lr 1e-5
    uv run finetune.py --checkpoint Qwen/Qwen3-8B-Base --dtype bfloat16 --lora-rank 16 --lr 2e-4 \\
        --gradient-checkpointing
"""

import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

from banking77.benchmark import (
    PeakMemory, Timer, benchmark_inference, environment_info, free_memory, model_size, training_summary,
)
from banking77.classifier import build_classifier, error_analysis, stratified_split
from banking77.embeddings import get_device
from banking77.finetune import EncoderClassifier, fit, make_text_loader, predict_logits
from banking77.lora import add_lora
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
    "last": {"hidden_size": 1024, "dropout": 0.58, "head_lr": 2.3e-4},  # mean's head, reused (not tuned)
    "vector": {"hidden_size": 512, "dropout": 0.57, "head_lr": 2.8e-4, "attention_size": 512},
}
# LoRA: the linear layers adapted (Qwen3 / Llama names: attention and MLP projections, all of them,
# as in QLoRA) and the dropout on their input. Not tuned.
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LORA_DROPOUT = 0.05
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--pooling", choices=["mean", "last", "vector"], default="mean",
                    help="tokens -> message vector: masked mean, last real token (for decoders), "
                         "or vector attention trained with the rest")
parser.add_argument("--dataset", default="PolyAI/banking77", help="HF dataset with train/test splits and text/label columns")
parser.add_argument("--checkpoint", default="google-bert/bert-large-cased",
                    help="HF encoder or decoder (e.g. microsoft/deberta-v3-large, Qwen/Qwen3-8B-Base)")
parser.add_argument("--num-train", type=int, default=None, help="use only N training examples (default: all)")
parser.add_argument("--val-fraction", type=float, default=0.0,
                    help="share of train held out (stratified, same split as train.py) to choose settings: "
                         "the test set is then not evaluated; 0 (default) = train on all of it for "
                         "exactly --epochs, then evaluate on test")
parser.add_argument("--epochs", type=int, default=5,
                    help="chosen on a 10%% validation split of train (2e-5, 3e-5, 5e-5 tried)")
parser.add_argument("--lr", type=float, default=2e-5,
                    help="encoder learning rate (peak), chosen on validation; with LoRA, the adapters' "
                         "(usually much higher, ~1e-4 to 5e-4)")
parser.add_argument("--head-lr", type=float, help="pooling and head learning rate (peak); default: the frozen baseline's")
parser.add_argument("--weight-decay", type=float, default=0.01, help="on weight matrices, encoder and head")
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--lora-rank", type=int, default=0,
                    help="0 (default) = full fine-tuning; r > 0 = freeze the encoder and train rank-r LoRA "
                         f"adapters on its {', '.join(LORA_TARGETS)} layers")
parser.add_argument("--lora-alpha", type=float, help="LoRA scaling numerator (update x alpha/rank); default: 2 x rank")
parser.add_argument("--dtype", choices=list(DTYPES), default="float32",
                    help="encoder weights; bfloat16 halves the memory (needed for 8B models), pooling and head "
                         "stay float32")
parser.add_argument("--gradient-checkpointing", action="store_true",
                    help="recompute the encoder's activations in the backward pass: less memory, ~30%% slower")
parser.add_argument("--save", type=Path, help="save the trained model (state dict and config) to this file")
parser.add_argument("--benchmark", action="store_true",
                    help="after the test evaluation, measure inference from raw text: latency at batch size 1, "
                         "throughput at batch size 32, peak memory (final runs only: not with --val-fraction)")
parser.add_argument("--gpu-hourly-rate", type=float, help="USD per hour of the machine, to estimate the training cost")
args = parser.parse_args()
run_start = time.perf_counter()
head_config = HEAD_DEFAULTS[args.pooling]
if args.head_lr is None:
    args.head_lr = head_config["head_lr"]
if args.lora_rank and args.lora_alpha is None:
    args.lora_alpha = 2.0 * args.lora_rank
if args.dtype != "float32" and not args.lora_rank:
    parser.error("--dtype bfloat16 needs --lora-rank: full fine-tuning would update 16-bit weights directly, "
                 "and AdamW's small updates get lost in rounding")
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
pooling = AttentionPooling(hidden_size, head_config["attention_size"]) if args.pooling == "vector" else args.pooling
print(f"Loading {args.checkpoint} ({args.dtype}) ...")
tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
encoder = AutoModel.from_pretrained(args.checkpoint, dtype=DTYPES[args.dtype])
if hasattr(encoder.config, "use_cache"):
    encoder.config.use_cache = False  # decoders: no key/value cache, it only serves text generation
if args.lora_rank:
    n_wrapped = add_lora(encoder, LORA_TARGETS, args.lora_rank, args.lora_alpha, LORA_DROPOUT)
    print(f"LoRA: rank {args.lora_rank}, alpha {args.lora_alpha:g}, on {n_wrapped} linear layers; rest of the encoder frozen")
if args.gradient_checkpointing:
    encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model = EncoderClassifier(encoder, head, pooling).to(device)

# model size; "head" counts the pooling network too
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
head_params = total - sum(p.numel() for p in model.encoder.parameters())
parameters = {
    "total_params": total,
    "trainable_params": trainable,
    "head_params": head_params,
    "lora_params": trainable - head_params if args.lora_rank else 0,
    "total_params_m": round(total / 1e6, 2),
    "trainable_params_m": round(trainable / 1e6, 2),
    "trainable_pct": round(100 * trainable / total, 3),
}
print(f"Total parameters: {total / 1e6:.1f}M | Trainable: {trainable / 1e6:.2f}M "
      f"({parameters['trainable_pct']:.2f}%), of which head {head_params / 1e6:.2f}M")

# train for --epochs; with validation, report the best epoch to choose settings; test is used only once, after
with Timer(device) as fit_timer, PeakMemory(device) as fit_memory:
    best_epoch, best_val_acc, history = fit(
        model,
        make_text_loader(train_x, train_y.tolist(), tokenizer, TRAIN_BATCH_SIZE, device, shuffle=True, seed=args.seed),
        make_text_loader(val_x, val_y.tolist(), tokenizer, EVAL_BATCH_SIZE, device) if use_val else None,
        epochs=args.epochs, encoder_lr=args.lr, head_lr=args.head_lr, weight_decay=args.weight_decay,
        warmup_fraction=WARMUP_FRACTION, max_grad_norm=MAX_GRAD_NORM,
    )
# tokenization happens inside the loop: it is part of the training time (no embedding extraction)
training = training_summary(fit_timer.seconds, len(train_y) * args.epochs, fit_memory.result, args.gpu_hourly_rate)
print(f"Training: {training['fit_seconds']:.1f}s, {training['samples_per_s']:.1f} samples/s, "
      f"peak memory {fit_memory.result['peak_gb']:.1f} GB")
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

# inference from raw text, on the trained model (final runs only: the accuracy check uses test)
inference = None
if args.benchmark and use_val:
    print("\n--benchmark skipped: tuning run (--val-fraction > 0)")
elif args.benchmark:
    model.eval()
    model.zero_grad(set_to_none=True)  # the gradients of the last step are not part of inference
    free_memory(device)

    def preprocess(batch_texts):
        return tokenizer(batch_texts, padding=True, truncation=True, return_tensors="pt").to(device)

    inference = benchmark_inference(preprocess, model, list(test["text"]), device, labels=y_true)
    inference["model_size"] = model_size([model])
    latency, throughput = inference["latency_batch_1"], inference["throughput"]
    print(f"Inference: p50 {latency['p50_ms']:.1f} ms, p95 {latency['p95_ms']:.1f} ms (batch 1) | "
          f"{throughput['samples_per_s']:.0f} messages/s (batch {throughput['batch_size']}) | "
          f"accuracy check {inference['accuracy_check']:.4f}")

# save the run: config + metrics + history per epoch + error analysis + efficiency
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
        **({"lora_targets": list(LORA_TARGETS), "lora_dropout": LORA_DROPOUT} if args.lora_rank else {}),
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
    "efficiency": {
        "training": training,
        "inference": inference,
        "run_seconds": round(time.perf_counter() - run_start, 1),
        "environment": environment_info(device),
    },
}
RUNS_DIR.mkdir(exist_ok=True)
run_path = RUNS_DIR / f"finetune-{now:%Y%m%d-%H%M%S}.json"
run_path.write_text(json.dumps(run, indent=2) + "\n")
print(f"Saved run: {run_path}")

if args.save:
    args.save.parent.mkdir(parents=True, exist_ok=True)
    # with LoRA, only the trained weights (adapters, pooling, head): the frozen encoder is --checkpoint
    state = model.state_dict() if not args.lora_rank else {
        name: p.detach() for name, p in model.named_parameters() if p.requires_grad}
    torch.save({"state_dict": state, "config": run["config"], "label_names": label_names}, args.save)
    print(f"Saved model: {args.save}")
