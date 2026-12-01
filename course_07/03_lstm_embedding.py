# Video 8 - Part 3: a sequence model -- Embedding + bidirectional LSTM (book 14.5)
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader
from imdb_utils import (accuracy, build_vocabulary, encode, test_data, train,
                        train_data, val_data)

max_tokens, max_length, hidden_dim = 30_000, 600, 64
vocab = build_vocabulary(train_data["text"], max_tokens)


def make_loader(data, shuffle=False):
    def collate(rows):
        seqs = [torch.tensor(encode(r["text"], vocab)[:max_length] or [1]) for r in rows]
        lengths = torch.tensor([len(s) for s in seqs])
        x = pad_sequence(seqs, batch_first=True, padding_value=0)  # pad with [PAD] = 0
        y = torch.tensor([[float(r["label"])] for r in rows])
        return x, lengths, y
    return DataLoader(data, batch_size=32, shuffle=shuffle, collate_fn=collate)


class LSTMClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(max_tokens, hidden_dim, padding_idx=0)  # word id -> vector
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.5)
        self.head = nn.Linear(2 * hidden_dim, 1)  # 2 directions

    def forward(self, x, lengths):
        x = self.embedding(x)                     # (batch, length, 64)
        # "pack" tells the LSTM where each review really ends, so it ignores [PAD]
        # (like mask_zero=True in Keras)
        x = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(x)                  # h: (2 directions, batch, 64)
        h = torch.cat([h[0], h[1]], dim=1)        # forward + backward final states
        return self.head(self.dropout(h))


model = LSTMClassifier()
print("Parameters:", sum(p.numel() for p in model.parameters()))
train(model, make_loader(train_data, shuffle=True), make_loader(val_data), name="lstm")
print("Test accuracy:", accuracy(model, make_loader(test_data)))
