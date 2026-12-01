# Video 11 - Part 2: a small diffusion model (book 17.2, on MNIST instead of flowers to keep it fast)
import math
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = 0.1307, 0.3081  # MNIST statistics: images get mean 0 and std 1, like the noise
tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([MEAN], [STD])])
loader = DataLoader(datasets.MNIST("data", train=True, download=True, transform=tf),
                    batch_size=128, shuffle=True, drop_last=True)


# ---------------------------------------------------------------- Diffusion schedule
def diffusion_schedule(t, min_signal=0.02, max_signal=0.95):
    """t = 1: (almost) pure noise, t = 0: (almost) pure image. noise^2 + signal^2 = 1."""
    start, end = math.acos(max_signal), math.acos(min_signal)
    angle = start + t * (end - start)
    return torch.sin(angle), torch.cos(angle)  # noise_rate, signal_rate


# ---------------------------------------------------------------- A small U-Net
class ResidualBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.body = nn.Sequential(
            nn.BatchNorm2d(c_in, affine=False),
            nn.Conv2d(c_in, c_out, 3, padding=1), nn.SiLU(),  # SiLU = "swish"
            nn.Conv2d(c_out, c_out, 3, padding=1),
        )

    def forward(self, x):
        return self.body(x) + self.skip(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Conv2d(1, 32, 1)
        self.down1 = ResidualBlock(32 + 1, 32)   # +1 channel: the noise rate
        self.down2 = ResidualBlock(32, 64)
        self.middle = ResidualBlock(64, 96)
        self.up2 = ResidualBlock(96 + 64, 64)    # concatenate the skip from down2
        self.up1 = ResidualBlock(64 + 32, 32)    # concatenate the skip from down1
        self.out = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.out.weight)          # start by predicting "no noise"
        nn.init.zeros_(self.out.bias)

    def forward(self, noisy, noise_rate):
        rate_map = noise_rate.expand(-1, 1, 28, 28)  # tell the model how noisy the image is
        s1 = self.down1(torch.cat([self.inp(noisy), rate_map], 1))  # 28x28
        s2 = self.down2(nn.functional.avg_pool2d(s1, 2))           # 14x14
        x = self.middle(nn.functional.avg_pool2d(s2, 2))           # 7x7
        x = self.up2(torch.cat([nn.functional.interpolate(x, scale_factor=2), s2], 1))
        x = self.up1(torch.cat([nn.functional.interpolate(x, scale_factor=2), s1], 1))
        return self.out(x)                                         # predicted noise


model = UNet().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# ---------------------------------------------------------------- Training: learn to predict the noise
for epoch in range(10):
    model.train()
    for images, _ in loader:
        images = images.to(device)
        noise = torch.randn_like(images)
        t = torch.rand(len(images), 1, 1, 1, device=device)        # random diffusion times
        noise_rate, signal_rate = diffusion_schedule(t)
        noisy = signal_rate * images + noise_rate * noise          # add noise
        loss = (model(noisy, noise_rate) - noise).abs().mean()     # MAE on the noise
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"epoch {epoch + 1}: loss = {loss.item():.4f}")


# ---------------------------------------------------------------- Generation: denoise pure noise step by step
@torch.no_grad()
def generate(num_images=32, steps=20):
    model.eval()
    x = torch.randn(num_images, 1, 28, 28, device=device)         # start from pure noise
    for step in range(steps):
        t = torch.full((num_images, 1, 1, 1), 1.0 - step / steps, device=device)
        noise_rate, signal_rate = diffusion_schedule(t)
        pred_noise = model(x, noise_rate)
        pred_image = (x - noise_rate * pred_noise) / signal_rate   # remove the predicted noise
        next_noise, next_signal = diffusion_schedule(t - 1.0 / steps)
        x = next_signal * pred_image + next_noise * pred_noise     # a bit less noisy
    return (pred_image * STD + MEAN).clamp(0, 1).cpu()


images = generate()
plt.figure(figsize=(8, 4))
for i in range(32):
    plt.subplot(4, 8, i + 1)
    plt.imshow(images[i, 0], cmap="gray")
    plt.axis("off")
plt.savefig("diffusion_samples.png")
print("Saved diffusion_samples.png")
