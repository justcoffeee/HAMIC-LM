"""One task model for every encoder: ``AutoModel`` plus a shared head.

Hugging Face's ``*ForSequenceClassification`` heads differ by architecture (BERT's tanh pooler,
DeBERTa's context pooler, ModernBERT's dense + norm head), so comparing encoders through them
would also compare heads. Here every encoder gets the same head, built and initialized the same
way:

* sequence / pair classification: the first position's hidden state -> dropout -> linear;
* token classification: every position -> dropout -> linear (labels on each word's first piece);
* extractive QA: every position -> linear to (start, end) logits; position 0 means "no answer".

The encoder's own configuration (its dropout included) is left as published.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from torch import nn

__all__ = ["TaskModel", "load_encoder"]

IGNORE = -100


def load_encoder(model_id: str, revision: str | None = None, dtype: Any = None) -> Any:
    """The bare encoder (no pooler, no task or LM head) of ``model_id``.

    Weights load in float32 unless ``dtype`` is given.

    Hub kernels are off: recent ``transformers`` versions otherwise download community CUDA
    kernels and query the Hub on every ``train()``/``eval()`` switch, which is slow and makes
    the numbers depend on the environment.
    """
    from transformers import AutoModel

    # For checkpoints without safetensors, ``transformers`` downloads a converted copy in a
    # background thread; the process cannot exit until that second download ends.
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    # fp32 master weights unless asked otherwise: ``from_pretrained`` otherwise keeps the
    # checkpoint's dtype (mDeBERTa-v3 ships fp16 weights, SEA-LION-ModernBERT declares bf16),
    # and pure half-precision training loses the optimizer's small updates.
    kwargs: dict[str, Any] = {
        "revision": revision,
        "use_kernels": False,
        "dtype": dtype if dtype is not None else torch.float32,
    }
    try:
        return AutoModel.from_pretrained(model_id, add_pooling_layer=False, **kwargs)
    except TypeError:  # architectures without a pooler take no such argument
        return AutoModel.from_pretrained(model_id, **kwargs)


class TaskModel(nn.Module):
    """An encoder with the shared head of one task kind.

    Args:
        encoder: A Hugging Face encoder returning ``last_hidden_state``.
        kind: ``"sequence"``, ``"pair"``, ``"token"`` or ``"qa"``.
        num_labels: Classes (ignored for QA).
        dropout: Dropout before the head's linear layer.
        init_std: Standard deviation of the head's weights (biases start at zero).
    """

    def __init__(
        self,
        encoder: nn.Module,
        kind: str,
        num_labels: int = 2,
        dropout: float = 0.1,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        if kind not in {"sequence", "pair", "token", "qa"}:
            raise ValueError(f"Unknown task kind: {kind}")
        self.encoder = encoder
        self.kind = kind
        config: Any = encoder.config
        hidden = int(config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 2 if kind == "qa" else num_labels)
        nn.init.normal_(self.head.weight, std=init_std)
        nn.init.zeros_(self.head.bias)
        self._takes_types = "token_type_ids" in _forward_args(encoder)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        start_positions: torch.Tensor | None = None,
        end_positions: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Logits (and the loss when targets are given)."""
        inputs: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None and self._takes_types:
            inputs["token_type_ids"] = token_type_ids
        hidden = self.encoder(**inputs).last_hidden_state
        out: dict[str, torch.Tensor] = {}
        if self.kind in {"sequence", "pair"}:
            logits = self.head(self.dropout(hidden[:, 0])).float()
            out["logits"] = logits
            if labels is not None:
                out["loss"] = nn.functional.cross_entropy(logits, labels)
        elif self.kind == "token":
            logits = self.head(self.dropout(hidden)).float()
            out["logits"] = logits
            if labels is not None:
                out["loss"] = nn.functional.cross_entropy(
                    logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE
                )
        else:
            logits = self.head(self.dropout(hidden)).float()
            # Padding can never be chosen as a start or an end.
            logits = logits.masked_fill(~attention_mask.bool().unsqueeze(-1), -1e4)
            start_logits, end_logits = logits.unbind(-1)
            out["start_logits"], out["end_logits"] = start_logits, end_logits
            if start_positions is not None and end_positions is not None:
                out["loss"] = (
                    nn.functional.cross_entropy(start_logits, start_positions)
                    + nn.functional.cross_entropy(end_logits, end_positions)
                ) / 2
        return out


def _forward_args(module: nn.Module) -> set[str]:
    import inspect

    return set(inspect.signature(module.forward).parameters)
