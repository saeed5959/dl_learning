from torch import nn
from torchvision import models, transforms
from pets_utils import get_pets_loaders, train, accuracy

weights = models.ResNet18_Weights.IMAGENET1K_V1  # trained on ImageNet (1.4M images)
model = models.resnet18(weights=weights)

# The pretrained model expects images prepared the same way as in its training
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    normalize,
])
test_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])
train_loader, val_loader, test_loader = get_pets_loaders(train_tf, test_tf)

# ---- Step 1: feature extraction
for p in model.parameters():
    p.requires_grad = False              # freeze the whole backbone
model.fc = nn.Linear(model.fc.in_features, 2)  # new head (trainable), 1000 classes -> 2

model = train(model, train_loader, val_loader, epochs=5, save_path="feature_extraction.pt")
print("Test accuracy after feature extraction:", accuracy(model, test_loader))

# ---- Step 2: fine-tuning
for p in model.parameters():
    p.requires_grad = True               # unfreeze
for m in model.modules():                # keep BatchNorm weights frozen (book 9.3)
    if isinstance(m, nn.BatchNorm2d):
        for p in m.parameters():
            p.requires_grad = False

model = train(model, train_loader, val_loader, epochs=5, lr=1e-5, save_path="fine_tuned.pt")
print("Test accuracy after fine-tuning:", accuracy(model, test_loader))
