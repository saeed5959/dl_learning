# Video 10 - Part 3: a tiny RAG (Retrieval-Augmented Generation) system (book 16.4.3)
#   pip install transformers
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

# ---- 1. Our "private knowledge": a few documents the LLM has never seen
documents = [
    "The deep learning course final exam is on the 20th of Dey, in room 204.",
    "Homework 3 is about ConvNets and must be submitted on the course website.",
    "The TA office hours are Sundays from 10 to 12.",
    "Late homework loses 10 percent of the grade per day.",
]

# ---- 2. Turn every document into a vector (an embedding)
emb_name = "sentence-transformers/all-MiniLM-L6-v2"
emb_tok = AutoTokenizer.from_pretrained(emb_name)
emb_model = AutoModel.from_pretrained(emb_name).eval()


def embed(texts):
    batch = emb_tok(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        out = emb_model(**batch).last_hidden_state           # one vector per token
    mask = batch["attention_mask"].unsqueeze(-1)
    vectors = (out * mask).sum(1) / mask.sum(1)              # average over real tokens
    return torch.nn.functional.normalize(vectors, dim=-1)


doc_vectors = embed(documents)                               # our tiny "vector database"

# ---- 3. Retrieve: find the documents closest to the question
question = "When is the final exam?"
scores = doc_vectors @ embed([question])[0]                  # cosine similarity
best = scores.topk(2).indices
context = "\n".join(documents[i] for i in best)
print("Retrieved:\n" + context)

# ---- 4. Generate: put the retrieved text into the prompt
llm_name = "HuggingFaceTB/SmolLM2-360M-Instruct"             # a small chat model
tok = AutoTokenizer.from_pretrained(llm_name)
llm = AutoModelForCausalLM.from_pretrained(llm_name).eval()

messages = [{"role": "user", "content":
             f"Use the context to answer the question.\nContext:\n{context}\nQuestion: {question}"}]
text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)  # chat format
ids = tok(text, return_tensors="pt")["input_ids"]
with torch.no_grad():
    out = llm.generate(ids, max_new_tokens=60, do_sample=False)
print("\nAnswer:", tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
