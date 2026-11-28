import torch
import numpy as np


x = np.array([1,2,7,8], dtype=np.float32)
y = torch.tensor(x)

print(y)
print(y.device)
y = torch.tensor([6,2,5,4], dtype=torch.float32)
print(y)

y = y.to(device="cuda")
print(y)

print(torch.cuda.is_available())