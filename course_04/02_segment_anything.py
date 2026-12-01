import urllib.request
import matplotlib.pyplot as plt
import torch
from PIL import Image
from transformers import SamModel, SamProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "facebook/sam-vit-base"  # the smallest SAM (~90M parameters)
model = SamModel.from_pretrained(model_name).to(device)
processor = SamProcessor.from_pretrained(model_name)

# Test image from the book: a bowl of fruits
urllib.request.urlretrieve("https://s3.amazonaws.com/keras.io/img/book/fruits.jpg", "fruits.jpg")
image = Image.open("fruits.jpg").convert("RGB")
image.thumbnail((1024, 1024))  # longest side -> 1024, like in the book
print("Image size:", image.size)


def segment(points=None, boxes=None):
    """Prompt SAM with points [[x, y]] or boxes [[x0, y0, x1, y1]]; returns 3 masks and scores."""
    inputs = processor(image,
                       input_points=[[points]] if points else None,
                       input_boxes=[boxes] if boxes else None,
                       return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
    )[0][0]  # (3, H, W): 3 candidate masks
    scores = outputs.iou_scores[0, 0].cpu()  # model's own quality score for each mask
    return masks, scores


def show(mask, title, points=None, box=None):
    plt.figure(figsize=(8, 8))
    plt.imshow(image)
    plt.imshow(mask.float(), alpha=0.5, cmap="Blues")  # mask on top of the image
    if points:
        plt.scatter(*zip(*points), c="green", marker="*", s=300)
    if box:
        x0, y0, x1, y1 = box
        plt.gca().add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, ec="red", fc="none", lw=2))
    plt.title(title)
    plt.axis("off")
    plt.savefig(title.replace(" ", "_") + ".png")


# Point coordinates are (x, y) in pixels. If a point misses the fruit on your image,
# open fruits.jpg, read the coordinates from the plot axes and change them here.

# 1. Point prompt on a peach
masks, scores = segment(points=[[580, 450]])
best = scores.argmax()
show(masks[best], "point prompt peach", points=[[580, 450]])

# 2. Point prompt on a banana, and all 3 candidate masks
masks, scores = segment(points=[[300, 550]])
for i in range(3):
    show(masks[i], f"banana mask {i} score {scores[i]:.2f}", points=[[300, 550]])

# 3. Box prompt around the mango
box = [520, 180, 770, 420]
masks, scores = segment(boxes=[box])
show(masks[scores.argmax()], "box prompt mango", box=box)
print("Saved the result images (.png)")
