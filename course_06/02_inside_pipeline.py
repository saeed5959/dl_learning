# Video 6 - Part 2: what pipeline() does inside: processor + model
import urllib.request
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

model_name = "google/vit-base-patch16-224"
processor = AutoImageProcessor.from_pretrained(model_name)  # resize + normalize, like training
model = AutoModelForImageClassification.from_pretrained(model_name)  # a normal PyTorch nn.Module

url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"
image = Image.open(urllib.request.urlopen(url)).convert("RGB")

inputs = processor(images=image, return_tensors="pt")  # {"pixel_values": tensor (1, 3, 224, 224)}
print("Input shape:", inputs["pixel_values"].shape)

model.eval()
with torch.no_grad():
    logits = model(**inputs).logits         # (1, 1000) scores

probs = logits.softmax(dim=-1)[0]
top = probs.topk(3)
for p, i in zip(top.values, top.indices):
    print(f"{model.config.id2label[i.item()]:30s} {p:.3f}")  # id2label: number -> class name
