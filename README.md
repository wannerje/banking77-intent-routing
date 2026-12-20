# Banking77 intent classification

Classify customer-support messages into the 77 intents of [Banking77](https://huggingface.co/datasets/PolyAI/banking77) (e.g. `card_arrival`, `transfer_timing`). A **frozen** transformer (`google-bert/bert-large-cased`) turns each message into one vector (mean pooling), and a small classifier is trained on top: an MLP or a logistic regression. Their settings were chosen with cross-validation on the training set; the test set is used only once, at the end.

## Status

This frozen-encoder setup is the **baseline**. Fine-tuning the encoder itself is done (see [Results](#results)). The next step is to compare encoders with the same head: DeBERTa-v3-large (full fine-tuning) and Qwen3 models from 0.6B to 8B parameters (LoRA).

- [x] Baseline: frozen encoder + logistic regression / MLP (results below)
- [x] Vector attention pooling on the frozen encoder (results below)
- [x] Full fine-tuning of the encoder, same head (results below)
- [x] Full fine-tuning with vector attention pooling (results below)
- [ ] Other encoders: DeBERTa-v3-large, fully fine-tuned
- [ ] Larger models with LoRA: Qwen3 0.6B, 1.7B, 4B and 8B (Base)

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
```

## Run

```bash
uv run train.py                       # MLP
uv run train.py --approach logreg     # logistic regression
uv run train.py --pooling vector      # MLP on learnable vector attention pooling
uv run train.py --help                # all options
uv run finetune.py                    # fine-tune the encoder with the mean-pooling MLP head
uv run finetune.py --pooling vector   # fine-tune the encoder with the vector attention MLP head
uv run finetune.py --checkpoint microsoft/deberta-v3-large --lr 1e-5   # another encoder
uv run finetune.py --checkpoint Qwen/Qwen3-8B-Base --dtype bfloat16 --lora-rank 16 --lr 2e-4 \
  --gradient-checkpointing            # LoRA: the encoder is frozen, low-rank adapters are trained
uv run compare.py                     # table of all saved runs
RATE=0.40 bash encoders.sh            # all the encoders, learning rates chosen on validation (see INSTANCE.md)
```

With `--lora-rank`, the encoder is loaded frozen and only small low-rank updates of its linear layers are trained, with the pooling and the head. `--dtype bfloat16` halves the memory of the encoder (needed for the 8B model on a 24 GB GPU); the pooling and the head stay in float32.

The first run computes the embeddings and caches them in `embeddings_cache/`; later runs take under a minute. Each run is saved in `runs/`.

Every run also records its training time, peak memory and environment (hardware, library versions, git commit). Add `--benchmark` to measure inference from raw text (latency at batch size 1, throughput at batch size 32, peak memory, model size), and `--gpu-hourly-rate` to estimate the training cost. Timings are only comparable on the same hardware, and peak memory on Apple Silicon is approximate (sampled).

Fine-tuning is much slower without an NVIDIA GPU: [INSTANCE.md](INSTANCE.md) shows how to run it on a rented one.

## Results

All models use BERT-large, are trained on the full BANKING77 training set (10,003 samples) and are evaluated once on the official test set (3,080 samples). All runs were done on one NVIDIA RTX 3090 (24 GB) rented on [Vast.ai](https://vast.ai) for $0.18 per hour.

| Encoder | Pooling | Classifier | Trainable params | Test accuracy | Test macro-F1 | Training time |
|---|---|---|---|---|---|---|
| Frozen | Mean | LogReg | 0.08M | 89.4% | 89.4% | 32 s |
| Frozen | Mean | MLP | 1.13M | 89.6% | 89.6% | 46 s |
| Frozen | Vector attention | MLP | 1.61M | 91.9% | 92.0% | 54 s |
| Fine-tuned | Mean | MLP | 334.7M | 93.2% | 93.2% | 6.2 min |
| Fine-tuned | Vector attention | MLP | 335.2M | **93.7%** | **93.7%** | 6.2 min |

### Findings

Fine-tuning the encoder beats every frozen model: with the same head, it adds 3.6 points with mean pooling and 1.8 points with vector attention. Vector attention alone already does a lot on the frozen encoder (+2.3 points) while training only 1.6M parameters instead of 335M, so it is a good trade-off when training resources are limited. At inference, though, all models cost about the same (about 11 ms per message), since each one still runs the full BERT-large. Once the encoder is fine-tuned, vector attention adds only 0.5 points, which is within noise.

### Where it still fails

The most frequent mistakes of the best model (fine-tuned, vector attention) are between intents that are close in meaning. Each intent has 40 test messages.

| True intent | Predicted as | Messages |
|---|---|---|
| `balance_not_updated_after_bank_transfer` | `transfer_not_received_by_recipient` | 5 |
| `balance_not_updated_after_bank_transfer` | `transfer_timing` | 4 |
| `card_arrival` | `card_delivery_estimate` | 4 |
| `get_disposable_virtual_card` | `getting_virtual_card` | 4 |
| `card_payment_not_recognised` | `compromised_card` | 4 |

`balance_not_updated_after_bank_transfer` is the hardest intent (F1 77.9%), as it was for every model.

### Experimental details

- Single runs with seed 1234 using the defaults in `train.py` and `finetune.py`. Differences under about 1 point are noise.
- Each fine-tuned model uses the same classification head as the frozen model with the same pooling. The head settings were tuned for the frozen encoder and reused unchanged.
- Encoder learning rate (2e-5) selected from {2e-5, 3e-5, 5e-5} on a 10% validation split over 5 epochs, separately for each pooling. Both chose 2e-5.
- The frozen models and the mean-pooling fine-tune were also run on an Apple M4 (24 GB), with results within 0.6 points of these. Fine-tuning takes about 6 minutes on the RTX 3090 and about 90 minutes on the M4.

## References

- Casanueva et al., 2020. *Efficient Intent Detection with Dual Sentence Encoders.* [arXiv:2003.04807](https://arxiv.org/abs/2003.04807) (the Banking77 dataset)
- Devlin et al., 2019. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
- He et al., 2021. *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* [arXiv:2111.09543](https://arxiv.org/abs/2111.09543)
- Hu et al., 2021. *LoRA: Low-Rank Adaptation of Large Language Models.* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Lin et al., 2017. *A Structured Self-attentive Sentence Embedding.* [arXiv:1703.03130](https://arxiv.org/abs/1703.03130) (attention pooling with a Tanh scoring MLP)
- Qwen Team, 2025. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
- Shen et al., 2018. *DiSAN: Directional Self-Attention Network for RNN/CNN-Free Language Understanding.* [arXiv:1709.04696](https://arxiv.org/abs/1709.04696) (multi-dimensional attention: one weight per feature)
