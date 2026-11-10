import torch
from torch.nn import Linear
import torch.nn.functional as F


class Model(torch.nn.Module):
    def __init__(self, layer_type, in_channels, out_channels, hidden_channels=16, n_hidden=2, seed=42,
                 feature_mask=None, feature_dropout=0.0):
        super(Model, self).__init__()
        torch.manual_seed(seed)
        if not 0.0 <= feature_dropout < 1.0:
            raise ValueError("feature_dropout must be in [0, 1)")
        self.feature_dropout = feature_dropout
        mask = None if feature_mask is None else torch.tensor(feature_mask, dtype=torch.float)
        if mask is not None and mask.shape != (in_channels,):
            raise ValueError("feature_mask must have one value per input feature")
        # Policy is checkpoint metadata, not a parameter; old state dicts load unchanged.
        self.register_buffer("input_feature_mask", mask, persistent=False)

        self.is_mlp = layer_type.__name__ == 'Linear'

        self.layer1 = layer_type(in_channels, hidden_channels)
        self.layer2 = torch.nn.ModuleList()

        for _ in range(n_hidden - 1):
            self.layer2.append(layer_type(hidden_channels, hidden_channels))

        self.classifier = Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        if self.input_feature_mask is not None:
            x = x * self.input_feature_mask
        x = F.dropout(x, p=self.feature_dropout, training=self.training)
        h = self.layer1(x) if self.is_mlp else self.layer1(x, edge_index)
        h = F.relu(h)

        for layer in self.layer2:
            h = layer(h) if self.is_mlp else layer(h, edge_index)
            h = F.relu(h)

        out = self.classifier(h)
        return out
