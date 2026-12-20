"""LoRA (Hu et al., 2021): freeze the encoder, and train a small low-rank update of some of its linear layers.

Each chosen nn.Linear (weight W, [out, in]) is wrapped so that it computes
    y = W x + b + (alpha / rank) * B A x
with A [rank, in] and B [out, rank] trainable, and W, b frozen. B starts at zero, so at the start
the model computes exactly what the pretrained encoder does. Only A and B (and the pooling and head
outside the encoder) are trained: for a Qwen3-8B with rank 16 on all its projections, about 0.5%
of the parameters.
"""

import math

from torch import nn


class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update.

    Input [..., in_features] -> output [..., out_features], like the wrapped layer.
    """

    def __init__(self, base, rank, alpha, dropout=0.0):
        super().__init__()
        self.base = base
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))  # as nn.Linear, and as in the paper's code
        nn.init.zeros_(self.lora_b.weight)                             # the update starts at 0
        self.dropout = nn.Dropout(dropout)
        self.scaling = alpha / rank

    def forward(self, x):
        return self.base(x) + self.lora_b(self.lora_a(self.dropout(x))) * self.scaling


def add_lora(model, targets, rank, alpha, dropout=0.0):
    """Freeze all of `model` and wrap every nn.Linear whose own name is in `targets` with LoRALinear.

    targets: layer names such as ("q_proj", "v_proj"), matched against the last part of each
    module's name. The new A and B are float32 (the optimizer keeps float32 weights even when the
    encoder is in bfloat16). Returns the number of layers wrapped; raises if none matched.
    """
    model.requires_grad_(False)
    matches = [(name, module) for name, module in model.named_modules()
               if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in targets]
    if not matches:
        raise ValueError(f"no nn.Linear named one of {sorted(targets)} in {type(model).__name__}")
    for name, module in matches:
        parent_name, _, child_name = name.rpartition(".")
        lora = LoRALinear(module, rank, alpha, dropout).to(module.weight.device)
        setattr(model.get_submodule(parent_name), child_name, lora)
    return len(matches)
