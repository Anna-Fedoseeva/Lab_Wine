from torch import nn


class WineMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes=(64, 32), dropout=0.2, n_classes=3):
        super().__init__()
        layers = []
        previous = input_size
        for size in hidden_sizes:
            layers.extend([nn.Linear(previous, size), nn.ReLU(), nn.Dropout(dropout)])
            previous = size
        layers.append(nn.Linear(previous, n_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
