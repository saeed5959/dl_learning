from torch import nn
from torchvision import transforms
from pets_utils import get_pets_loaders, train, accuracy


class ResidualBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),  # padding=1 keeps the size
            nn.BatchNorm2d(c_out),                            # normalize, then activate
            nn.ReLU(),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # 1x1 conv with stride 2 so the shortcut has the same shape as the block output
        self.shortcut = nn.Conv2d(c_in, c_out, 1, stride=2, bias=False)

    def forward(self, x):
        return self.block(x) + self.shortcut(x)  # the residual connection


model = nn.Sequential(
    nn.Conv2d(3, 32, 5, bias=False),
    ResidualBlock(32, 64),
    ResidualBlock(64, 128),
    ResidualBlock(128, 256),
    ResidualBlock(256, 512),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(),
    nn.Dropout(0.5),
    nn.Linear(512, 2),
)

train_tf = transforms.Compose([
    transforms.Resize((180, 180)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomResizedCrop(180, scale=(0.8, 1.0)),
    transforms.ToTensor(),
])
test_tf = transforms.Compose([transforms.Resize((180, 180)), transforms.ToTensor()])
train_loader, val_loader, test_loader = get_pets_loaders(train_tf, test_tf)

model = train(model, train_loader, val_loader, epochs=30, save_path="residual.pt")
print("Test accuracy:", accuracy(model, test_loader))
