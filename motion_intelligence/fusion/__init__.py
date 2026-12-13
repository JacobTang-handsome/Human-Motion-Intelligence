import torch
from torch import nn

from ..encoders import Sensors


class Fusion(nn.Module):
    def __init__(self, mode: str, drop: float):
        super().__init__()
        self.encode = Sensors()
        self.mode = mode
        self.drop = drop

    def forward(self, x):
        q = x[..., 1]
        if self.mode == "teacher":
            q = q * q.new_tensor([0, 0, 1, 0, 0])
        elif self.mode != "E":
            q = q * q.new_tensor([1, 0, 0, 0, 0])
        elif self.training:
            keep = torch.rand((len(x), 1, 5), device=x.device) >= self.drop
            keep[:, :, 0] = True
            q = q * keep
        return torch.cat(
            [v * q[:, :, j : j + 1] for j, v in enumerate(self.encode(x))] + [q], -1
        )
