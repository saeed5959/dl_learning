# Video 10 - Part 1: how an LLM generates text, one token at a time (book 16.2)
#   pip install transformers
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---- The causal mask: each position may only look at itself and the past
print(torch.tril(torch.ones(5, 5)).int())  # row = word, 1 = "can attend to"

# ---- A small pretrained GPT-style (decoder-only) model
name = "HuggingFaceTB/SmolLM2-135M"  # base model: trained only to predict the next token
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name).eval()


def generate(prompt, choose_next, max_new_tokens=40):
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits = model(ids).logits[0, -1]       # scores for the NEXT token only
        next_id = choose_next(logits)
        ids = torch.cat([ids, next_id.view(1, 1)], dim=1)  # add it and repeat
    return tokenizer.decode(ids[0])


# ---- Sampling strategies
def greedy(logits):
    return logits.argmax()                          # always the most likely token


def sample(logits, temperature=1.0):
    probs = torch.softmax(logits / temperature, dim=-1)  # low T = safer, high T = wilder
    return torch.multinomial(probs, 1)


def top_k(logits, k=5, temperature=1.0):
    values, indices = logits.topk(k)                # keep only the k best candidates
    choice = torch.multinomial(torch.softmax(values / temperature, dim=-1), 1)
    return indices[choice]


prompt = "A piece of advice"
print("\nGREEDY:\n", generate(prompt, greedy))
print("\nTEMPERATURE 2.0:\n", generate(prompt, lambda l: sample(l, 2.0)))
print("\nTEMPERATURE 0.7:\n", generate(prompt, lambda l: sample(l, 0.7)))
print("\nTOP-K (k=5):\n", generate(prompt, lambda l: top_k(l, 5)))

# In practice the library does all of this for you:
#   model.generate(ids, max_new_tokens=40, do_sample=True, temperature=0.7, top_k=50)
