# Banking77 intent classification

Classify customer-support messages into the 77 intents of [Banking77](https://huggingface.co/datasets/PolyAI/banking77) (e.g. `card_arrival`, `transfer_timing`). A **frozen** transformer (`google-bert/bert-large-cased`) turns each message into one vector (mean pooling), and a small classifier is trained on top: an MLP or a logistic regression. Their settings were chosen with cross-validation on the training set; the test set is used only once, at the end.

## Status

This frozen-encoder setup is the **baseline**. The next step is to fine-tune the encoder itself and compare against it.

- [x] Baseline: frozen encoder + logistic regression / MLP (results below)
- [ ] Fine-tuning techniques (in progress)

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
```

## Run

```bash
uv run train.py                       # MLP
uv run train.py --approach logreg     # logistic regression
uv run train.py --help                # all options
```

The first run computes the embeddings and caches them in `embeddings_cache/`; later runs take under a minute. Each run is saved in `runs/`.

## Results

Test set (3,080 messages), trained on all of train (10,003):

| Classifier | Test accuracy | Test macro-F1 |
|---|---|---|
| Logistic regression | 89.3% | 89.3% |
| MLP, 1 hidden layer | 89.7% | 89.7% |

Both classifiers use the defaults in `train.py`, which reproduce these numbers. Their settings (regularization for logistic regression; learning rate, hidden size, dropout, weight decay and number of epochs for the MLP) were chosen with 5-fold cross-validation on the training set only. The MLP then trains for a fixed number of epochs on all of train, with no data held out.

The two are tied within noise (about ±1 point on this test set). Most errors are between near-identical intents.
