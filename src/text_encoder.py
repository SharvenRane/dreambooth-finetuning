"""A tiny text encoder that stands in for a large pretrained text tower.

DreamBooth conditions the diffusion model on a text prompt. A real system uses a
frozen CLIP or T5 text encoder, which is hundreds of megabytes and needs a
download. For an offline, testable repo we use a small learned embedding tower
that maps a short token sequence to a pooled conditioning vector. The diffusion
architecture around it is real: the UNet cross conditions on whatever vector this
produces, exactly as it would with a heavyweight encoder.

The important DreamBooth detail lives in the vocabulary. The instance prompt uses
a rare identifier token (the classic "sks") bound to a class noun, while the
class prompt uses only the class noun. Keeping the identifier rare is what lets
the model attach the subject to it without overwriting the class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn


@dataclass(frozen=True)
class TokenVocab:
    """A fixed small vocabulary mapping words to integer ids.

    Index 0 is reserved as a padding token.
    """

    words: tuple[str, ...]

    @classmethod
    def default(cls) -> "TokenVocab":
        return cls(words=("<pad>", "a", "photo", "of", "sks", "dog", "cat", "toy"))

    def __post_init__(self) -> None:
        if self.words[0] != "<pad>":
            raise ValueError("index 0 must be the <pad> token")
        if len(set(self.words)) != len(self.words):
            raise ValueError("vocabulary words must be unique")

    @property
    def size(self) -> int:
        return len(self.words)

    @property
    def pad_id(self) -> int:
        return 0

    def encode(self, prompt: str, max_len: int = 8) -> list[int]:
        """Turn a whitespace separated prompt into padded token ids."""
        lookup = {w: i for i, w in enumerate(self.words)}
        ids: list[int] = []
        for tok in prompt.lower().split():
            if tok not in lookup:
                raise KeyError(f"token {tok!r} not in vocabulary")
            ids.append(lookup[tok])
        if len(ids) > max_len:
            raise ValueError(f"prompt longer than max_len={max_len}")
        ids = ids + [self.pad_id] * (max_len - len(ids))
        return ids

    def encode_batch(self, prompts: Sequence[str], max_len: int = 8) -> torch.Tensor:
        return torch.tensor(
            [self.encode(p, max_len=max_len) for p in prompts], dtype=torch.long
        )


class TinyTextEncoder(nn.Module):
    """Embed token ids and pool them into one conditioning vector per prompt.

    Padding tokens are masked out of the mean pool so that prompt length does not
    dilute the signal.
    """

    def __init__(self, vocab_size: int, embed_dim: int = 16, pad_id: int = 0) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """token_ids is (B, L) long. Returns (B, embed_dim) float."""
        if token_ids.dim() != 2:
            raise ValueError("token_ids must be shaped (batch, length)")
        emb = self.embedding(token_ids)  # (B, L, E)
        mask = (token_ids != self.pad_id).float().unsqueeze(-1)  # (B, L, 1)
        denom = mask.sum(dim=1).clamp_min(1.0)  # (B, 1)
        pooled = (emb * mask).sum(dim=1) / denom  # (B, E)
        return self.proj(pooled)
