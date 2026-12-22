"""Vector attention pooling: token vectors -> one message vector, trained jointly with the classifier.

The encoder stays frozen: its token vectors are cached (embeddings.py, kind "tokens"),
and only the pooling network and the classification head are trained.

A score MLP (hidden -> attention_size -> hidden, Tanh; train.py uses 512), shared by all tokens, gives one weight per token
and per feature. Padding tokens are masked out, the scores go through a softmax over the tokens,
and the message vector is the weighted sum of the original token vectors:
[batch, seq_len, hidden] -> [batch, hidden], whatever seq_len.
"""

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def mean_pool(token_vectors, mask):
    """Masked mean of the token vectors, ignoring padding.

    token_vectors [batch, seq_len, hidden], mask [batch, seq_len] (1 or True = real token) -> [batch, hidden].
    """
    mask = mask.unsqueeze(-1).to(token_vectors.dtype)
    return (token_vectors * mask).sum(dim=1) / mask.sum(dim=1)


def last_token_pool(token_vectors, mask):
    """Vector of the last real token of each message, for decoders (each token only sees the ones before it,
    so the last one has seen the whole message). Works with padding on either side.

    token_vectors [batch, seq_len, hidden], mask [batch, seq_len] (1 or True = real token) -> [batch, hidden].
    """
    positions = torch.arange(mask.shape[1], device=mask.device)
    last = (positions * mask.long()).argmax(dim=1)  # [batch]: index of the last real token
    return token_vectors[torch.arange(len(last), device=last.device), last]


class AttentionPooling(nn.Module):
    def __init__(self, hidden_size, attention_size=128):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_size, attention_size),
            nn.Tanh(),
            nn.Linear(attention_size, hidden_size),
        )

    def forward(self, tokens, mask):
        """tokens [batch, seq_len, hidden], mask [batch, seq_len] (True = real token) -> [batch, hidden]."""
        scores = self.score(tokens)  # [batch, seq_len, hidden]
        scores = scores.masked_fill(~mask.unsqueeze(-1), float("-inf"))  # padding gets weight 0
        weights = scores.softmax(dim=1)  # over the tokens of each message, for each feature
        return (weights * tokens).sum(dim=1)


class PooledClassifier(nn.Module):
    """Attention pooling followed by a classification head, trained together.

    Takes a batch (tokens, mask) as made by `pad_batch`, returns logits.
    """

    def __init__(self, pooling, head):
        super().__init__()
        self.pooling = pooling
        self.head = head

    def forward(self, batch):
        tokens, mask = batch
        return self.head(self.pooling(tokens, mask))


def attention_num_parameters(hidden_size, attention_size=128):
    """Trainable parameters of the pooling network: two linear layers."""
    return hidden_size * attention_size + attention_size + attention_size * hidden_size + hidden_size


# ---------- variable-length batches ----------

class TokenDataset(Dataset):
    """Messages as token vectors of different lengths: a list of [length_i, hidden] tensors."""

    def __init__(self, sequences, labels):
        self.sequences, self.labels = sequences, labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, i):
        return self.sequences[i], self.labels[i]


def pad_batch(examples):
    """collate_fn: pad to the longest message of the batch -> ((tokens, mask), labels).

    Tokens are cached in float16; they are computed with in float32.
    """
    sequences, labels = zip(*examples)
    tokens = pad_sequence(sequences, batch_first=True).float()
    lengths = torch.tensor([len(s) for s in sequences], device=tokens.device)
    mask = torch.arange(tokens.shape[1], device=tokens.device) < lengths.unsqueeze(1)
    return (tokens, mask), torch.stack(labels)
