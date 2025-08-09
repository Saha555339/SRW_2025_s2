from __future__ import annotations
from typing import Union
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
import pandas as pd
from torch.utils.data import Dataset


def get_tokenizer(name: str = "deepvk/RuModernBERT-base") -> AutoTokenizer:
    return AutoTokenizer.from_pretrained(name)

TOKENIZER = get_tokenizer()
MAX_LEN = 512


class FTBertFFT(nn.Module):
    """RuModernBERT → projection → FFTNet‑mix → mean‑pool → regression."""

    def __init__(self, pretrained_name: str = "deepvk/RuModernBERT-base", *,
                 embed_dim: int = 128, unfreeze_last_n: int = 0,
                 max_len: int = 512):
        super().__init__()

        self.embed_dim = embed_dim
        self.max_len   = max_len
        self.lfreq_ref = max_len // 2 + 1

        self.bert = AutoModel.from_pretrained(pretrained_name)
        for p in self.bert.parameters():
            p.requires_grad_(False)
        if unfreeze_last_n:
            for layer in self.bert.encoder.layer[-unfreeze_last_n:]:
                for p in layer.parameters():
                    p.requires_grad_(True)

        hidden = self.bert.config.hidden_size
        self.proj = nn.Linear(hidden, embed_dim)

        g = torch.randn(embed_dim, self.lfreq_ref) / (embed_dim * self.lfreq_ref) ** 0.5
        self.freq_gate = nn.Parameter(g)

        self.regressor = nn.Linear(embed_dim, 1)

    def _get_gate_view(self, Lf: int) -> torch.Tensor:
        """Return gate slice/pad to match current Lf without altering param."""
        E, Lf_ref = self.freq_gate.shape
        if Lf == Lf_ref:
            return self.freq_gate
        elif Lf < Lf_ref:
            return self.freq_gate[:, :Lf]
        else:
            pad = torch.zeros(E, Lf - Lf_ref, device=self.freq_gate.device,
                              dtype=self.freq_gate.dtype)
            return torch.cat([self.freq_gate, pad], dim=1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, *,
                return_embedding: bool = False) -> Union[torch.Tensor, tuple]:
        x = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        x = self.proj(x.last_hidden_state)

        B, L, E = x.shape
        Lf = L // 2 + 1

        gate = self._get_gate_view(Lf).t()[None]
        fft  = torch.fft.rfft(x, dim=1)             # (B, Lf, E)
        fft  = fft * gate                           # complex mult (gate real)
        x    = torch.fft.irfft(fft, n=L, dim=1)     # (B, L, E)

        # Mean‑pool
        mask_exp = attention_mask.unsqueeze(-1)
        emb = (x * mask_exp).sum(1) / mask_exp.sum(1).clamp(min=1e-6)

        pred = self.regressor(emb)                  # (B, 1)
        return (pred, emb) if return_embedding else pred


class NewsDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.texts = df["news_text"].astype(str).tolist()
        self.targets = df["target"].astype("float32").to_numpy()
    def __len__(self):
        return len(self.targets)
    def __getitem__(self, idx):
        return self.texts[idx], self.targets[idx]

def collate(batch):
    texts, targets = zip(*batch)
    enc = TOKENIZER(list(texts), padding=True, truncation=True,
                    max_length=MAX_LEN, return_tensors="pt")
    targets = torch.tensor(targets, dtype=torch.float32)
    return enc["input_ids"], enc["attention_mask"], targets
