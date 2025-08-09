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

    def __len__(self): return len(self.df)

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
    def __init__(self, model_name='deepvk/RuModernBERT-base'):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        for p in self.bert.parameters():
            p.requires_grad = False

        for name, p in self.bert.named_parameters():
            if "encoder.layer.11" in name or "encoder.layer.10" in name:
                p.requires_grad = True

        self.norm = nn.LayerNorm(self.bert.config.hidden_size)

        self.feature_extractor = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU()
        )

        self.head = nn.Linear(64, 1)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        x = self.norm(out.last_hidden_state[:, 0])
        embedding_64 = self.feature_extractor(x)
        prediction = self.head(embedding_64).squeeze(-1)
        return prediction, embedding_64.detach()
