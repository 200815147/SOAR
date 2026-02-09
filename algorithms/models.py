from torch import nn


class MLP(nn.Module):
    def __init__(self, input_dim, embed_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, embed_dim), nn.LeakyReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, x):
        return self.mlp(x)