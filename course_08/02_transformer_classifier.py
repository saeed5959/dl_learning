# Video 9 - Part 2: a small Transformer encoder for IMDb sentiment, written by hand
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from imdb_utils import (accuracy, build_vocabulary, encode, test_data, train,
                        train_data, val_data)

max_tokens, max_length, dim = 30_000, 256, 64  # attention cost grows with length^2, so 256
vocab = build_vocabulary(train_data["text"], max_tokens)


def make_loader(data, shuffle=False):
    def collate(rows):
        seqs = [torch.tensor(encode(r["text"], vocab)[:max_length] or [1]) for r in rows]
        x = pad_sequence(seqs, batch_first=True, padding_value=0)  # [PAD] = 0
        y = torch.tensor([[float(r["label"])] for r in rows])
        return x, y
    return DataLoader(data, batch_size=32, shuffle=shuffle, collate_fn=collate)


class TransformerBlock(nn.Module):
    """One encoder block: self-attention -> add & norm -> feed-forward -> add & norm."""

    def __init__(self, dim, num_heads=4, ff_dim=128, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.feed_forward = nn.Sequential(nn.Linear(dim, ff_dim), nn.ReLU(), nn.Linear(ff_dim, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        a, _ = self.attention(x, x, x, key_padding_mask=pad_mask)  # words look at each other, not at [PAD]
        x = self.norm1(x + self.dropout(a))                         # residual connection + LayerNorm
        x = self.norm2(x + self.dropout(self.feed_forward(x)))      # same around the feed-forward
        return x


class TransformerClassifier(nn.Module):
    def __init__(self, num_blocks=2):
        super().__init__()
        self.token_embedding = nn.Embedding(max_tokens, dim, padding_idx=0)  # what the word is
        self.position_embedding = nn.Embedding(max_length, dim)             # where the word is
        self.blocks = nn.ModuleList([TransformerBlock(dim) for _ in range(num_blocks)])
        self.dropout = nn.Dropout(0.5)
        self.head = nn.Linear(dim, 1)

    def forward(self, x):
        pad_mask = x == 0                                    # True where the token is [PAD]
        positions = torch.arange(x.shape[1], device=x.device)
        h = self.token_embedding(x) + self.position_embedding(positions)
        for block in self.blocks:
            h = block(h, pad_mask)
        keep = (~pad_mask).unsqueeze(-1).float()             # average over real words only
        h = (h * keep).sum(dim=1) / keep.sum(dim=1)
        return self.head(self.dropout(h))


model = TransformerClassifier()
print("Parameters:", sum(p.numel() for p in model.parameters()))
train(model, make_loader(train_data, shuffle=True), make_loader(val_data), name="transformer")
print("Test accuracy:", accuracy(model, make_loader(test_data)))

# Note: PyTorch also has a ready-made block: nn.TransformerEncoderLayer(dim, 4, 128, batch_first=True)
