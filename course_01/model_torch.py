import torch
import torch.nn as nn



class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)



x = torch.linspace(-1, 1, 100).unsqueeze(1)
y = 2 * x + 1


model = LinearModel()
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for epoch in range(200):
    pred = model(x)
    loss = loss_fn(pred, y)

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item()}")

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print(model.linear.weight.item(), model.linear.bias.item())