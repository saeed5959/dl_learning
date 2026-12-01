from transformers import pipeline

image_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"

# 1. Text: is a sentence positive or negative?
classifier = pipeline("sentiment-analysis",
                      model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
print(classifier(["I love this course!", "The exam was really hard."]))

# 2. Image classification (ImageNet, 1000 classes)
image_classifier = pipeline("image-classification", model="google/vit-base-patch16-224")
print(image_classifier(image_url)[:3])  # top 3 guesses

# 3. Zero-shot: you choose the labels, no training needed
zero_shot = pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")
print(zero_shot(image_url, candidate_labels=["a cat", "a dog", "a car"]))

# 4. Text generation with a small language model
generator = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-135M-Instruct")
print(generator("Deep learning is", max_new_tokens=30)[0]["generated_text"])
