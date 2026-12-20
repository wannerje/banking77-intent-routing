"""Collect the saved runs into one table: accuracy, parameters, training and inference efficiency.

    uv run compare.py                    # final runs (evaluated on test), as a Markdown table
    uv run compare.py --all              # tuning runs too (their cost counts in the total)
    uv run compare.py --csv runs.csv     # also write a CSV

Timings are only comparable between runs on the same hardware: the device and GPU are columns.
Runs made before efficiency was recorded have empty efficiency columns.
"""

import argparse
import csv
import json
from pathlib import Path

RUNS_DIR = Path("runs")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--runs", type=Path, default=RUNS_DIR, help="folder with the run JSON files")
parser.add_argument("--all", action="store_true", help="include tuning runs (no test score)")
parser.add_argument("--csv", type=Path, help="also write the table to this CSV file")
args = parser.parse_args()


def get(data, *keys):
    """data[k1][k2]..., or None if any level is missing."""
    for key in keys:
        if not isinstance(data, dict) or data.get(key) is None:
            return None
        data = data[key]
    return data


def model_name(config):
    """e.g. 'bert-large-cased fine-tuned, mean pooling' or 'Qwen3-8B-Base LoRA r16, mean pooling'."""
    encoder = (config.get("checkpoint") or "").split("/")[-1]
    pooling = f"{config.get('pooling', 'mean')} pooling"
    if config.get("approach") == "finetune":
        how = f"LoRA r{config['lora_rank']}" if config.get("lora_rank") else "fine-tuned"
        return f"{encoder} {how}, {pooling}"
    return f"{encoder} frozen, {pooling}, {config.get('approach')}"


rows = []
for path in sorted(args.runs.glob("*.json")):
    run = json.loads(path.read_text())
    if "metrics" not in run:  # tune.py summaries
        continue
    is_final = run["metrics"].get("test_acc") is not None
    if not is_final and not args.all:
        continue
    efficiency = run.get("efficiency") or {}
    training, inference = efficiency.get("training"), efficiency.get("inference")
    rows.append({
        "run": path.stem,
        "model": model_name(run["config"]),
        "kind": "final" if is_final else "tuning",
        "lr": run["config"].get("lr"),
        "seed": run["config"].get("seed"),
        "gpu": get(efficiency, "environment", "gpu") or run["config"].get("device"),
        "test_acc": get(run, "metrics", "test_acc"),
        "test_macro_f1": get(run, "metrics", "test_macro_f1"),
        "val_acc": get(run, "metrics", "val_acc"),
        "trainable_params_m": get(run, "parameters", "trainable_params_m"),
        "train_s": get(training, "total_seconds"),
        "extraction_s": get(training, "embedding_extraction_seconds"),
        "train_samples_per_s": get(training, "samples_per_s"),
        "train_peak_gb": get(training, "peak_memory", "peak_gb"),
        "train_cost_usd": get(training, "estimated_cost_usd"),
        "latency_p50_ms": get(inference, "latency_batch_1", "p50_ms"),
        "latency_p95_ms": get(inference, "latency_batch_1", "p95_ms"),
        "infer_samples_per_s": get(inference, "throughput", "samples_per_s"),
        "infer_peak_gb": get(inference, "peak_memory", "peak_gb"),
        "model_mb": get(inference, "model_size", "total_mb"),
    })


PERCENT_COLUMNS = {"test_acc", "test_macro_f1", "val_acc"}


def fmt(column, value):
    if value is None:
        return ""
    if column in PERCENT_COLUMNS:
        return f"{100 * value:.1f}%"
    if column == "lr":
        return f"{value:g}"  # e.g. 2e-05
    if isinstance(value, float):
        return f"{value:,.4f}" if column.endswith("_usd") else f"{value:,.2f}"
    return str(value)


if not rows:
    print(f"No runs found in {args.runs}")
else:
    columns = list(rows[0])
    print("| " + " | ".join(columns) + " |")
    print("|" + "---|" * len(columns))
    for row in rows:
        print("| " + " | ".join(fmt(c, row[c]) for c in columns) + " |")
    print("\naccuracies are on test (final runs) or validation (tuning runs); "
          "train_s includes embedding extraction for frozen encoders when it was recorded")

if args.csv and rows:
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.csv}")
