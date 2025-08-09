import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import AutoModel


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_LEN = 128
MODEL_NAME = 'deepvk/RuModernBERT-base'


class NewsDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.df = df
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        encoded = self.tokenizer(
            row["news_text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt"
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0).long(),
            "attention_mask": encoded["attention_mask"].squeeze(0).long(),
            "target": torch.tensor(row["target"], dtype=torch.float32)
        }


class ModernBERTRegressor(nn.Module):
    def __init__(self, model_name: str = MODEL_NAME):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)

        for p in self.bert.parameters():
            p.requires_grad = False

        for name, p in self.bert.named_parameters():
            if "encoder.layer.11" in name or "encoder.layer.10" in name:
                p.requires_grad = True

        hidden = self.bert.config.hidden_size
        d_model = 32
        n_heads = 4

        self.norm_bert = nn.LayerNorm(hidden)
        self.proj = nn.Linear(hidden, d_model)

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=0.1, batch_first=True
        )
        self.ln_attn = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, d_model),
        )
        self.ln_ffn = nn.LayerNorm(d_model)

        self.to_embed64 = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU()
        )
        self.head = nn.Linear(64, 1)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        x = self.norm_bert(out.last_hidden_state)
        x = self.proj(x)

        key_padding_mask = (attention_mask == 0)

        attn_out, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.ln_attn(x + attn_out)

        x = self.ln_ffn(x + self.ffn(x))

        mask = attention_mask.unsqueeze(-1).float()
        emb32 = (x * mask).sum(1) / mask.sum(1).clamp_min(1e-6)

        embedding_64 = self.to_embed64(emb32)
        prediction = self.head(embedding_64).squeeze(-1)
        return prediction, embedding_64.detach()
