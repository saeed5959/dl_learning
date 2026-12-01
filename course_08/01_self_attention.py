# Video 9 - Part 1: self-attention step by step
import torch

torch.manual_seed(0)
words = ["the", "train", "left", "the", "station"]
dim = 8
x = torch.randn(len(words), dim)  # one vector per word (in a real model: an embedding)

# Three learned projections: query ("what am I looking for?"),
# key ("what do I contain?"), value ("what do I give if chosen?")
W_q, W_k, W_v = torch.randn(dim, dim), torch.randn(dim, dim), torch.randn(dim, dim)
Q, K, V = x @ W_q, x @ W_k, x @ W_v

scores = Q @ K.T / dim ** 0.5           # how well each word matches every other word
weights = torch.softmax(scores, dim=-1)  # each row sums to 1
output = weights @ V                     # new vector = weighted mix of all words

print("attention weights (row = word, column = word it looks at):")
for w, row in zip(words, weights):
    print(f"{w:8s}", " ".join(f"{v:.2f}" for v in row))
print("output shape:", output.shape)     # same shape as the input: (5 words, 8)

# PyTorch has this built in, with several "heads" in parallel:
mha = torch.nn.MultiheadAttention(embed_dim=dim, num_heads=2, batch_first=True)
out, attn = mha(x[None], x[None], x[None])  # query = key = value = x -> SELF-attention
print("nn.MultiheadAttention output:", out.shape)
