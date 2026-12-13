from torch import nn


class Sensors(nn.Module):
    def __init__(self):
        super().__init__()
        self.modalities = nn.ModuleList([nn.Linear(1, 6) for _ in range(4)])
        self.locations = nn.Embedding(5, 6)

    def forward(self, x):
        for slot, mod in enumerate((0, 0, 1, 2, 3)):
            yield (
                self.modalities[mod](x[:, :, slot, :1]) + self.locations.weight[slot]
            ).tanh()
