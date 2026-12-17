# Banking77 intent classification

Classify customer-support messages into the 77 intents of [Banking77](https://huggingface.co/datasets/PolyAI/banking77) (e.g. `card_arrival`, `transfer_timing`). A **frozen** transformer (`google-bert/bert-large-cased`) turns each message into one vector (mean pooling), and a small classifier is trained on top: an MLP or a logistic regression. Their settings were chosen with cross-validation on the training set; the test set is used only once, at the end.

## Status

This frozen-encoder setup is the **baseline**. The next step is to fine-tune the encoder itself and compare against it.

- [x] Baseline: frozen encoder + logistic regression / MLP (results below)
- [x] Vector attention pooling on the frozen encoder (results below)
- [x] Full fine-tuning of the encoder, same head (results below)
- [ ] Other fine-tuning techniques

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
```

The first run computes the embeddings and caches them in `embeddings_cache/`; later runs take under a minute. Each run is saved in `runs/`.

## Results

All models use BERT-large and are trained on the full BANKING77 training set (10,003 samples) and evaluated on the official test set (3,080 samples).

| Encoder | Pooling | Classifier | Trainable params | Accuracy | Macro-F1 |
|---|---|---|---|---|---|
| Frozen | Mean | LogReg | 0.08M | 89.3% | 89.3% |
| Frozen | Mean | MLP | 1.13M | 89.7% | 89.7% |
| Frozen | Vector attention | MLP | 1.61M | 92.5% | 92.5% |
| Fine-tuned | Mean | MLP | 334.7M | **93.2%** | **93.2%** |

### Experimental details

- Single runs with seed 1234 using the defaults in `train.py` and `finetune.py`. Differences under about 1 point are noise.
- Fine-tuning uses the same classification head as the frozen mean-pooling MLP.
- Encoder learning rate (2e-5) selected from {2e-5, 3e-5, 5e-5} on a 10% validation split over 5 epochs. The three were within 0.5 points on validation. Head learning rate (2.3e-4) was tuned for the frozen encoder and reused unchanged.
- Fine-tuning takes approximately 90 minutes on an Apple M4 (24 GB).

## References

- Casanueva et al., 2020. *Efficient Intent Detection with Dual Sentence Encoders.* [arXiv:2003.04807](https://arxiv.org/abs/2003.04807) (the Banking77 dataset)
- Devlin et al., 2019. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
- Lin et al., 2017. *A Structured Self-attentive Sentence Embedding.* [arXiv:1703.03130](https://arxiv.org/abs/1703.03130) (attention pooling with a Tanh scoring MLP)
- Shen et al., 2018. *DiSAN: Directional Self-Attention Network for RNN/CNN-Free Language Understanding.* [arXiv:1709.04696](https://arxiv.org/abs/1709.04696) (multi-dimensional attention: one weight per feature)
