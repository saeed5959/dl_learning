import collections
import re

text = "The quick brown fox jumped over the lazy dog."

# ---- Character tokens and word tokens
chars = re.findall(r".", text.lower())
words = re.findall(r"[\w]+|[.,!?;]", text.lower())
print("chars:", chars[:12], "...", len(chars), "tokens")
print("words:", words, len(words), "tokens")

# ---- Indexing with a vocabulary ("[UNK]" = unknown word)
vocabulary = {"[UNK]": 0, "the": 1, "quick": 2, "brown": 3, "fox": 4,
              "jumped": 5, "over": 6, "dog": 7, ".": 8}
print("indices:", [vocabulary.get(w, 0) for w in words])  # "lazy" -> 0

# ---- Subword tokens: a few steps of byte-pair encoding (BPE)
data = ["the quick brown fox", "the slow brown fox", "the quick brown foxhound"]
counts = collections.Counter(" ".join(word) for line in data for word in line.split())
# counts = {"t h e": 3, "q u i c k": 2, "b r o w n": 3, ...}

for step in range(8):
    pairs = collections.Counter()
    for word, freq in counts.items():
        symbols = word.split()
        for pair in zip(symbols[:-1], symbols[1:]):
            pairs[pair] += freq
    first, second = max(pairs, key=pairs.get)  # the most frequent pair...
    pattern = re.compile(rf"(?<!\S){re.escape(first)} {re.escape(second)}(?!\S)")
    counts = {pattern.sub(first + second, w): c for w, c in counts.items()}  # ...is merged
    print(f"merge {first}+{second}:", list(counts))

# ---- A real subword tokenizer (the one used by GPT-2)
from transformers import AutoTokenizer

gpt2 = AutoTokenizer.from_pretrained("openai-community/gpt2")
print(gpt2.tokenize(text))  # rare words are split into pieces
print(gpt2(text)["input_ids"])
