# IMDb movie reviews (book 14.3) + a simple word tokenizer + a training loop
import collections
import re

import torch
from datasets import load_dataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- Data
imdb = load_dataset("stanfordnlp/imdb")              # 25,000 train + 25,000 test reviews
split = imdb["train"].train_test_split(test_size=0.2, seed=1337)
train_data, val_data, test_data = split["train"], split["test"], imdb["test"]
# each row: {"text": "...", "label": 0 (negative) or 1 (positive)}


# ---------------------------------------------------------------- Tokenizer
def tokenize(text, ngrams=1):
    text = text.lower().replace("<br />", " ")         # standardize
    tokens = re.findall(r"[\w']+|[.,!?;]", text)       # split
    if ngrams == 2:                                    # add bigrams: "not bad", "very good"
        tokens += [a + " " + b for a, b in zip(tokens[:-1], tokens[1:])]
    return tokens


def build_vocabulary(texts, max_tokens, ngrams=1):
    counts = collections.Counter()
    for text in texts:
        counts.update(tokenize(text, ngrams))
    words = ["[PAD]", "[UNK]"] + [w for w, _ in counts.most_common(max_tokens - 2)]
    return {w: i for i, w in enumerate(words)}         # index


def encode(text, vocab, ngrams=1):
    return [vocab.get(t, 1) for t in tokenize(text, ngrams)]  # 1 = [UNK]


# ---------------------------------------------------------------- Training (binary classification)
def accuracy(model, loader):
    model.eval()
    correct, n = 0, 0
    with torch.no_grad():
        for batch in loader:
            *inputs, y = [t.to(device) for t in batch]
            correct += ((model(*inputs) > 0).float() == y).sum().item()
            n += len(y)
    return correct / n


def train(model, train_loader, val_loader, epochs=10, name="model"):
    model.to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss()  # sigmoid + binary crossentropy in one
    optimizer = torch.optim.Adam(model.parameters())
    best, patience = 0, 0
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            *inputs, y = [t.to(device) for t in batch]
            loss = loss_fn(model(*inputs), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val_acc = accuracy(model, val_loader)
        print(f"[{name}] epoch {epoch + 1}: val accuracy = {val_acc:.3f}")
        if val_acc > best:
            best, patience = val_acc, 0
            torch.save(model.state_dict(), f"{name}.pt")
        else:
            patience += 1
            if patience == 2:  # early stopping
                break
    model.load_state_dict(torch.load(f"{name}.pt"))
