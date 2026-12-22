"""Character-only replacement for Dialog.query. All weights start from scratch."""
from collections.abc import Sequence

import torch
from torch import nn


MAX_LEN = 32
PAD, UNK = 0, 1
ALPHABET = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя 0123456789.,?!:;-"
CHAR_IDS = {ch: i for i, ch in enumerate(ALPHABET, start=2)}


class TextQuery(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(CHAR_IDS) + 2, 32, padding_idx=PAD)
        self.convs = nn.ModuleList([
            nn.Conv1d(32, 64, 5, padding=2),
            nn.Conv1d(64, 96, 5, padding=2),
            nn.Conv1d(96, 128, 3, padding=1),
        ])
        self.head = nn.Linear(128, 3)

    @staticmethod
    def encode(texts: Sequence[str]) -> torch.Tensor:
        """Return right-padded CPU LongTensor [B, 32]; unknown characters use UNK."""
        if isinstance(texts, str):
            raise TypeError("Expected a sequence of strings, not a single string")
        rows = []
        for i, text in enumerate(texts):
            text = text.lower()
            if len(text) > MAX_LEN:
                raise ValueError(f"texts[{i}] has {len(text)} characters; maximum is {MAX_LEN}")
            ids = [CHAR_IDS.get(ch, UNK) for ch in text]
            rows.append(ids + [PAD] * (MAX_LEN - len(ids)))
        return torch.tensor(rows, dtype=torch.long, device="cpu").reshape(len(rows), MAX_LEN)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Map [B, L] character IDs to [B, 3] raw logits."""
        padding = ids.eq(PAD).unsqueeze(1)
        x = self.embedding(ids).transpose(1, 2)
        for conv in self.convs:
            # Keep padded positions from feeding later convolutions or the global max.
            x = conv(x).relu().masked_fill(padding, 0)
        return self.head(x.amax(dim=-1))
