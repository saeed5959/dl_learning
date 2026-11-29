import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"


def get_pets_loaders(train_tf, test_tf, batch_size=32):
    # target_types="binary-category" gives two labels: 0 = cat, 1 = dog
    def load(split, tf):
        return datasets.OxfordIIITPet("data", split=split, target_types="binary-category",
                                      transform=tf, download=True)

    trainval_aug = load("trainval", train_tf)  # same images, with augmentation
    trainval = load("trainval", test_tf)       # same images, without augmentation
    test_set = load("test", test_tf)

    # first 80% of trainval for training, the rest for validation
    idx = torch.randperm(len(trainval), generator=torch.Generator().manual_seed(0)).tolist()
    cut = int(0.8 * len(idx))
    train_set = Subset(trainval_aug, idx[:cut])
    val_set = Subset(trainval, idx[cut:])

    return (DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2),
            DataLoader(val_set, batch_size=batch_size, num_workers=2),
            DataLoader(test_set, batch_size=batch_size, num_workers=2))


def accuracy(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(dim=1) == labels).sum().item()
    return correct / len(loader.dataset)


def train(model, train_loader, val_loader, epochs=10, lr=1e-3, save_path="best.pt"):
    model.to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    # only parameters with requires_grad=True are trained (matters for frozen models)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_acc = 0
    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            loss = loss_fn(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val_acc = accuracy(model, val_loader)
        print(f"epoch {epoch + 1}: loss = {loss.item():.3f}, val accuracy = {val_acc:.3f}")
        if val_acc > best_acc:  # keep the best model (like ModelCheckpoint in Keras)
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
    model.load_state_dict(torch.load(save_path))
    return model
