# Video 10 - Part 2: LoRA (Low-Rank Adaptation) from scratch (book 16.3.3)
import torch
from torch import nn


class LoRALinear(nn.Module):
    """A frozen Linear layer + a small trainable update: x @ A @ B."""

    def __init__(self, linear: nn.Linear, rank=8):
        super().__init__()
        self.linear = linear
        self.linear.weight.requires_grad = False                   # freeze the big matrix
        self.A = nn.Parameter(torch.randn(linear.in_features, rank) * 0.01)
        self.B = nn.Parameter(torch.zeros(rank, linear.out_features))  # starts at 0: no change

    def forward(self, x):
        return self.linear(x) + x @ self.A @ self.B


layer = LoRALinear(nn.Linear(2048, 2048, bias=False), rank=8)
frozen = sum(p.numel() for p in layer.parameters() if not p.requires_grad)
trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
print(f"frozen: {frozen:,}  trainable: {trainable:,}  ({100 * trainable / frozen:.1f}%)")
# frozen: 4,194,304  trainable: 32,768  (0.8%)

# On a real LLM you would use the peft library (pip install peft):
#   from peft import LoraConfig, get_peft_model
#   config = LoraConfig(r=8, target_modules=["q_proj", "k_proj"])
#   model = get_peft_model(model, config)
#   model.print_trainable_parameters()
