#!/usr/bin/env bash
# Compare encoders, all with the same mean-pooling MLP head, seed and data:
#   bert-large        full fine-tuning (the current baseline, learning rate already chosen)
#   deberta-v3-large  full fine-tuning
#   qwen3-0.6b ... qwen3-8b  Qwen3 Base models with LoRA (rank 16, bfloat16)
#
# For each model:
#   1. choose the learning rate on a 10% validation split of train (test not used);
#      skipped when the model has a single learning rate
#   2. train on all of train with it for each seed in SEEDS, and evaluate once on test
#
#   RATE=0.40 bash encoders.sh                      # all models
#   RATE=0.40 SEEDS="1234 1 2" bash encoders.sh     # three seeds per final model
#   RATE=0.40 bash encoders.sh qwen3-0.6b qwen3-1.7b  # only these
#   RATE=0.40 EXTRA="--num-train 800 --epochs 1" bash encoders.sh qwen3-0.6b  # quick check that it runs
#
# Logs go to runs/logs/, runs to runs/; then: uv run compare.py --all
set -euo pipefail

RATE=${RATE:?set RATE to the instance price in USD per hour, e.g. RATE=0.40}
SEEDS=${SEEDS:-1234}
EXTRA=${EXTRA:-}   # more finetune.py options, added last (so they override the ones here)
EPOCHS=5
VAL_FRACTION=0.1
ALL_MODELS="bert-large deberta-v3-large qwen3-0.6b qwen3-1.7b qwen3-4b qwen3-8b"
LORA="--dtype bfloat16 --lora-rank 16"
LORA_LRS="1e-4 2e-4 5e-4"

# sets CHECKPOINT, OPTIONS and LRS (learning rates to try) for a model name
model_settings() {
  case $1 in
    bert-large)       CHECKPOINT=google-bert/bert-large-cased; OPTIONS=""; LRS="2e-5" ;;
    deberta-v3-large) CHECKPOINT=microsoft/deberta-v3-large;   OPTIONS=""; LRS="5e-6 1e-5 2e-5" ;;
    qwen3-0.6b)       CHECKPOINT=Qwen/Qwen3-0.6B-Base; OPTIONS=$LORA; LRS=$LORA_LRS ;;
    qwen3-1.7b)       CHECKPOINT=Qwen/Qwen3-1.7B-Base; OPTIONS=$LORA; LRS=$LORA_LRS ;;
    qwen3-4b)         CHECKPOINT=Qwen/Qwen3-4B-Base;   OPTIONS=$LORA; LRS=$LORA_LRS ;;
    # gradient checkpointing so that it fits a 24 GB GPU; can be removed on a 48 GB+ one
    qwen3-8b)         CHECKPOINT=Qwen/Qwen3-8B-Base;   OPTIONS="$LORA --gradient-checkpointing"; LRS=$LORA_LRS ;;
    *) echo "unknown model: $1 (one of: $ALL_MODELS)" >&2; exit 1 ;;
  esac
}

mkdir -p runs/logs
for name in ${@:-$ALL_MODELS}; do
  model_settings "$name"

  # 1. learning rate with the best validation accuracy (the first one on a tie)
  best_lr=$LRS best_acc=""
  if [ "$(echo $LRS | wc -w)" -gt 1 ]; then
    for lr in $LRS; do
      log=runs/logs/sweep-$name-lr$lr.log
      uv run finetune.py --checkpoint $CHECKPOINT $OPTIONS --lr $lr --epochs $EPOCHS \
        --val-fraction $VAL_FRACTION --gpu-hourly-rate $RATE $EXTRA 2>&1 | tee $log
      acc=$(sed -n 's/^Best epoch: .* (val acc: \([0-9.]*\)).*/\1/p' $log)
      echo "$name lr $lr: val acc $acc" | tee -a runs/logs/sweep-summary.txt
      if [ -z "$best_acc" ] || awk "BEGIN {exit !($acc > $best_acc)}"; then
        best_lr=$lr best_acc=$acc
      fi
    done
    echo "$name: chosen lr $best_lr (val acc $best_acc)" | tee -a runs/logs/sweep-summary.txt
  fi

  # 2. final models: all of train, evaluated once on test
  for seed in $SEEDS; do
    uv run finetune.py --checkpoint $CHECKPOINT $OPTIONS --lr $best_lr --epochs $EPOCHS --seed $seed \
      --benchmark --gpu-hourly-rate $RATE $EXTRA 2>&1 | tee runs/logs/final-$name-seed$seed.log
  done
done
