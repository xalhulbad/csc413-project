"""
Defines RULPredictor, a sequence-to-one recurrent neural network (supporting Elman RNN,
GRU, and LSTM cells) with a 32-unit ReLU fully connected regression head for C-MAPSS
FD001 Remaining Useful Life (RUL) estimation.
"""

import torch.nn as nn


class RULPredictor(nn.Module):
    """Sequence-to-one recurrent network for RUL prediction."""

    def __init__(
        self,
        cell_type="lstm",
        input_size=14,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    ):
        super().__init__()
        rnn_dropout = dropout if num_layers > 1 else 0.0

        if cell_type == "rnn":
            self.rnn = nn.RNN(
                input_size,
                hidden_size,
                num_layers=num_layers,
                nonlinearity="tanh",
                batch_first=True,
                dropout=rnn_dropout,
            )
        elif cell_type == "gru":
            self.rnn = nn.GRU(
                input_size,
                hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
            )
        elif cell_type == "lstm":
            self.rnn = nn.LSTM(
                input_size,
                hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
            )
        else:
            raise ValueError(f"Unknown cell_type: {cell_type}")

        # Fully connected regression head: H -> 32 (ReLU) -> 1
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        # x has shape (batch_size, W, 14); initial hidden/cell states default to zeros
        out = self.rnn(x)
        if isinstance(self.rnn, nn.LSTM):
            _, (h_n, _) = out
        else:
            _, h_n = out

        # Use final time step from top recurrent layer: h_t^(2)
        h_last = h_n[-1]
        z_hat = self.head(h_last).squeeze(-1)
        return z_hat
