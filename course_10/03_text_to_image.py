# Video 11 - Part 3: a pretrained text-to-image model (book 17.3), needs a GPU (Colab T4 is fine)
#   pip install diffusers transformers accelerate
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16,  # half precision: half the memory
).to("cuda")

prompt = "A NASA astronaut riding an origami elephant in New York City"

# 1. Text -> image
image = pipe(prompt, generator=torch.manual_seed(0)).images[0]
image.save("astronaut.png")

# 2. Negative prompt: steer AWAY from something
image = pipe(prompt, negative_prompt="blue color", generator=torch.manual_seed(0)).images[0]
image.save("astronaut_no_blue.png")

# 3. Number of denoising steps: from blurry to sharp
steps = [5, 10, 20, 30]
images = [pipe(prompt, num_inference_steps=s, generator=torch.manual_seed(0)).images[0] for s in steps]
row = Image.new("RGB", (512 * len(images), 512))
for i, img in enumerate(images):
    row.paste(img, (512 * i, 0))
row.save("steps.png")
print("Saved astronaut.png, astronaut_no_blue.png, steps.png")
