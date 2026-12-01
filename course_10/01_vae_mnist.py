# Video 11 - Part 1: a Variational Autoencoder (VAE) on MNIST (book 17.1)
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import datasets, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
latent_dim = 2  # a 2D latent space, so we can draw it

# All 70,000 MNIST digits (no labels needed)
tf = transforms.ToTensor()
data = ConcatDataset([datasets.MNIST("data", train=t, download=True, transform=tf) for t in (True, False)])
loader = DataLoader(data, batch_size=128, shuffle=True)


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(  # image -> features (strides, not max pooling)
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.ReLU(),   # 28 -> 14
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),  # 14 -> 7
            nn.Flatten(), nn.Linear(64 * 7 * 7, 16), nn.ReLU(),
        )
        self.z_mean = nn.Linear(16, latent_dim)     # center of the distribution
        self.z_log_var = nn.Linear(16, latent_dim)  # its spread (log of the variance)
        self.decoder = nn.Sequential(  # latent point -> image
            nn.Linear(latent_dim, 64 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 64, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),  # 7 -> 14
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),  # 14 -> 28
            nn.Conv2d(32, 1, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, x):
        h = self.encoder(x)
        mean, log_var = self.z_mean(h), self.z_log_var(h)
        z = mean + torch.exp(0.5 * log_var) * torch.randn_like(mean)  # sample a random point
        return self.decoder(z), mean, log_var


model = VAE().to(device)
optimizer = torch.optim.Adam(model.parameters())

for epoch in range(10):  # the book trains 30 epochs
    for x, _ in loader:  # labels are ignored
        x = x.to(device)
        reconstruction, mean, log_var = model(x)
        # 1. reconstruction loss: the output should look like the input
        rec_loss = nn.functional.binary_cross_entropy(reconstruction, x, reduction="sum") / len(x)
        # 2. KL loss: keep the latent distribution close to a normal distribution around 0
        kl_loss = -0.5 * torch.sum(1 + log_var - mean ** 2 - log_var.exp()) / len(x)
        loss = rec_loss + kl_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"epoch {epoch + 1}: reconstruction = {rec_loss.item():.1f}, KL = {kl_loss.item():.2f}")

# Walk over a grid of points in the 2D latent space and decode each one
n = 20
grid = torch.linspace(-1, 1, n)
canvas = torch.zeros(28 * n, 28 * n)
model.eval()
with torch.no_grad():
    for i, y in enumerate(grid.flip(0)):
        for j, x in enumerate(grid):
            digit = model.decoder(torch.tensor([[x, y]], device=device))[0, 0].cpu()
            canvas[i * 28:(i + 1) * 28, j * 28:(j + 1) * 28] = digit
plt.figure(figsize=(10, 10))
plt.imshow(canvas, cmap="Greys_r")
plt.axis("off")
plt.savefig("vae_latent_grid.png")
print("Saved vae_latent_grid.png")
