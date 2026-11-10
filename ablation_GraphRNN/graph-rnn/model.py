import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class GraphLevelRNN(torch.nn.Module):
    def __init__(
        self,
        input_size,
        embedding_size,
        hidden_size,
        num_layers,
        output_size=None,
        edge_feature_len=1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.edge_feature_len = edge_feature_len
        self.linear_in = torch.nn.Linear(input_size * edge_feature_len, embedding_size)
        self.relu = torch.nn.ReLU()
        self.gru = torch.nn.GRU(
            embedding_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.linear_out1 = None
        self.linear_out2 = None
        if output_size is not None:
            self.linear_out1 = torch.nn.Linear(hidden_size, embedding_size)
            self.linear_out2 = torch.nn.Linear(embedding_size, output_size)
        self.hidden = None

    def reset_hidden(self):
        self.hidden = None

    def forward(self, x, x_lens=None):
        batch_size, sequence_length = x.shape[:2]
        x = x.reshape(batch_size, sequence_length, -1)
        x = self.relu(self.linear_in(x))

        packed = x_lens is not None
        if packed:
            x = pack_padded_sequence(
                x, x_lens.cpu(), batch_first=True, enforce_sorted=False
            )
        x, self.hidden = self.gru(x, self.hidden)
        if packed:
            x, _ = pad_packed_sequence(x, batch_first=True)

        if self.linear_out1 is not None:
            x = self.relu(self.linear_out1(x))
            x = self.linear_out2(x)
        return x


class EdgeLevelRNN(torch.nn.Module):
    def __init__(
        self,
        embedding_size,
        hidden_size,
        num_layers,
        edge_feature_len=1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.edge_feature_len = edge_feature_len
        self.linear_in = torch.nn.Linear(edge_feature_len, embedding_size)
        self.relu = torch.nn.ReLU()
        self.gru = torch.nn.GRU(
            embedding_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.linear_out1 = torch.nn.Linear(hidden_size, embedding_size)
        self.linear_out2 = torch.nn.Linear(embedding_size, edge_feature_len)
        self.sigmoid = torch.nn.Sigmoid()
        self.hidden = None

    def set_first_layer_hidden(self, h):
        if h.dim() == 3:
            h = h[:, -1, :]
        first_layer = h.unsqueeze(0)
        remaining = torch.zeros(
            self.num_layers - 1,
            h.shape[0],
            self.hidden_size,
            device=h.device,
            dtype=h.dtype,
        )
        self.hidden = torch.cat([first_layer, remaining], dim=0)

    def forward(self, x, x_lens=None, return_logits=False):
        if self.hidden is None:
            raise RuntimeError("Hidden state not set!")
        x = self.relu(self.linear_in(x))

        packed = x_lens is not None
        if packed:
            x = pack_padded_sequence(
                x, x_lens.cpu(), batch_first=True, enforce_sorted=False
            )
        x, self.hidden = self.gru(x, self.hidden)
        if packed:
            x, _ = pad_packed_sequence(x, batch_first=True)

        x = self.relu(self.linear_out1(x))
        logits = self.linear_out2(x)
        return logits if return_logits else self.sigmoid(logits)


class EdgeLevelMLP(torch.nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        edge_feature_len=1,
    ):
        super().__init__()
        self.edge_feature_len = edge_feature_len
        self.output_size = output_size
        self.linear1 = torch.nn.Linear(input_size, hidden_size)
        self.linear2 = torch.nn.Linear(hidden_size, output_size * edge_feature_len)
        self.relu = torch.nn.ReLU()
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, x, return_logits=False):
        x = self.relu(self.linear1(x))
        logits = self.linear2(x)
        logits = logits.reshape(*logits.shape[:-1], self.output_size, self.edge_feature_len)
        return logits if return_logits else self.sigmoid(logits)
