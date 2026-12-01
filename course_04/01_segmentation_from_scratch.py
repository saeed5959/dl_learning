import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
img_size = (200, 200)

# ---------------------------------------------------------------- Data
image_tf = transforms.Compose([transforms.Resize(img_size), transforms.ToTensor()])
mask_tf = transforms.Compose([
    transforms.Resize(img_size, interpolation=transforms.InterpolationMode.NEAREST),
    transforms.PILToTensor(),
    transforms.Lambda(lambda m: m.squeeze(0).long() - 1),
])


def load(split):
    return datasets.OxfordIIITPet("data", split=split, target_types="segmentation",
                                  transform=image_tf, target_transform=mask_tf, download=True)


train_loader = DataLoader(load("trainval"), batch_size=32, shuffle=True, num_workers=2)
val_loader = DataLoader(load("test"), batch_size=32, num_workers=2)

# ---------------------------------------------------------------- Model
def conv(c_in, c_out, stride=1):
    return [nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1), nn.ReLU()]


def up(c_in, c_out, stride=1):
    return [nn.ConvTranspose2d(c_in, c_out, 3, stride=stride, padding=1,
                               output_padding=stride - 1), nn.ReLU()]


model = nn.Sequential(
    *conv(3, 64, stride=2), *conv(64, 64),        # 200 -> 100
    *conv(64, 128, stride=2), *conv(128, 128),    # 100 -> 50
    *conv(128, 256, stride=2), *conv(256, 256),   # 50 -> 25
    *up(256, 256), *up(256, 256, stride=2),       # 25 -> 50
    *up(256, 128), *up(128, 128, stride=2),       # 50 -> 100
    *up(128, 64), *up(64, 64, stride=2),          # 100 -> 200
    nn.Conv2d(64, 3, 3, padding=1),               # 3 scores per pixel
).to(device)


# ---------------------------------------------------------------- IoU metric
def foreground_iou(model, loader):
    """Intersection over Union for class 0 (the animal)."""
    model.eval()
    inter, union = 0, 0
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            pred = model(images).argmax(dim=1)  # class with the highest score per pixel
            p, t = pred == 0, masks == 0
            inter += (p & t).sum().item()
            union += (p | t).sum().item()
    return inter / union


# ---------------------------------------------------------------- Training
loss_fn = nn.CrossEntropyLoss()  # works per pixel: output (N, 3, H, W), mask (N, H, W)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
best_iou = 0
for epoch in range(30):
    model.train()
    for images, masks in train_loader:
        images, masks = images.to(device), masks.to(device)
        loss = loss_fn(model(images), masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    iou = foreground_iou(model, val_loader)
    print(f"epoch {epoch + 1}: loss = {loss.item():.3f}, val foreground IoU = {iou:.3f}")
    if iou > best_iou:
        best_iou = iou
        torch.save(model.state_dict(), "segmentation.pt")

# ---------------------------------------------------------------- Show one prediction
model.load_state_dict(torch.load("segmentation.pt"))
model.eval()
image, mask = load("test")[4]
with torch.no_grad():
    pred = model(image[None].to(device)).argmax(dim=1)[0].cpu()

for i, (title, picture) in enumerate([("image", image.permute(1, 2, 0)),
                                       ("true mask", mask), ("predicted mask", pred)]):
    plt.subplot(1, 3, i + 1)
    plt.imshow(picture)
    plt.title(title)
    plt.axis("off")
plt.savefig("prediction.png")
print("Saved prediction.png")
