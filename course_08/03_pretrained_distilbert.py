# Video 9 - Part 3: fine-tune a pretrained Transformer (DistilBERT) on IMDb
#   pip install transformers datasets
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "distilbert/distilbert-base-uncased"  # pretrained on a lot of English text

tokenizer = AutoTokenizer.from_pretrained(model_name)  # its OWN subword tokenizer
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

imdb = load_dataset("stanfordnlp/imdb")
train_data = imdb["train"].shuffle(seed=0).select(range(4000))  # only 4,000 reviews: enough!
test_data = imdb["test"].shuffle(seed=0).select(range(2000))


def collate(rows):
    batch = tokenizer([r["text"] for r in rows], truncation=True, max_length=256,
                      padding=True, return_tensors="pt")      # input_ids + attention_mask
    batch["labels"] = torch.tensor([r["label"] for r in rows])
    return batch


train_loader = DataLoader(train_data, batch_size=16, shuffle=True, collate_fn=collate)
test_loader = DataLoader(test_data, batch_size=32, collate_fn=collate)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)  # small learning rate: fine-tuning
for epoch in range(2):
    model.train()
    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss  # the model computes cross-entropy itself when given labels
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"epoch {epoch + 1}: loss = {loss.item():.3f}")

model.eval()
correct = 0
with torch.no_grad():
    for batch in test_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        correct += (model(**batch).logits.argmax(-1) == batch["labels"]).sum().item()
print("Test accuracy:", correct / len(test_data))
