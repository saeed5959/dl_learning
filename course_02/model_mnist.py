import torch
from torchvision import datasets, transforms
from torch import nn
from torch.utils.tensorboard import SummaryWriter

device = "cuda" if torch.cuda.is_available() else "cpu"


writer = SummaryWriter(f"runs/test_mnist")

def get_mnist_loaders(batch_size=128):
    to_tensor = transforms.ToTensor()
    train_set = datasets.MNIST("data", train=True, download=True, transform=to_tensor)
    test_set = datasets.MNIST("data", train=False, download=True, transform=to_tensor)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000)
    return train_loader, test_loader


def train(model, train_loader, epochs=3, lr=1e-3):
    model.to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            loss = loss_fn(model(images), labels)  # 1. forward pass + loss
            optimizer.zero_grad()                  # 2. clear old gradients
            loss.backward()                        # 3. compute gradients
            optimizer.step()                       # 4. update weights
            total_loss += loss.item()
        print(f"epoch {epoch + 1}: loss = {total_loss / len(train_loader):.4f}")
        writer.add_scalar("loss", total_loss / len(train_loader), epoch)


def evaluate(model, test_loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(dim=1) == labels).sum().item()
    accuracy = correct / len(test_loader.dataset)
    print(f"Test accuracy: {accuracy:.4f}")
    return accuracy

# model 1
# model = nn.Sequential(
#     nn.Flatten(),          # 28x28 image -> vector of 784 numbers
#     nn.Linear(784, 128),   # fully connected layer (Dense in Keras)
#     nn.ReLU(),
#     nn.Linear(128, 10),    # 10 classes; no softmax: CrossEntropyLoss applies it
# )

# model 2
class MLP(nn.Module):
    def __init__(self, hidden=128, num_classes=10):
        super().__init__()
        # 1. create the layers
        self.flatten = nn.Flatten()
        self.hidden = nn.Linear(784, hidden)
        self.out = nn.Linear(hidden, num_classes)

    def forward(self, x):
        # 2. say how data flows through them
        x = self.flatten(x)
        x = self.hidden(x).relu()
        return self.out(x)


model = MLP()

train_loader, test_loader = get_mnist_loaders()
train(model, train_loader, epochs=3)
evaluate(model, test_loader)

writer.close()