# models.py
from __future__ import annotations

from typing import Optional, List
import torch.nn as nn


class BiLSTM(nn.Module):
    """
    Flexible (Bi)LSTM acoustic model for CTC.

    Required for Part 3 experiments:
      - num_layers (3.1.3)
      - hidden_dims/model_dims (3.1.3)
      - dropout (3.1.1)
      - bidirectional True/False (3.1.3)
      - optional: layer_norm (extra stabilisation)
      - optional: projection head depth (3.1.3: "increase number of FF layers")

    Input:  feat  [T, B, F]  (batch_first=False)
    Output: logits [T, B, V]
    """

    def __init__(
        self,
        num_layers: int,
        in_dims: int,
        hidden_dims: int,
        out_dims: int,
        dropout: float = 0.0,
        bidirectional: bool = True,
        *,
        layer_norm: bool = False,
        proj_layers: int = 1,
        proj_hidden: Optional[int] = None,
    ):
        super().__init__()

        dropout = float(dropout)

        # LSTM internal dropout only active when num_layers > 1
        lstm_dropout = dropout if num_layers > 1 else 0.0

        self.lstm = nn.LSTM(
            input_size=in_dims,
            hidden_size=hidden_dims,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=lstm_dropout,
        )

        rnn_out = hidden_dims * (2 if bidirectional else 1)

        self.use_layer_norm = bool(layer_norm)
        self.ln = nn.LayerNorm(rnn_out) if self.use_layer_norm else None

        # External dropout (works even for 1-layer LSTM)
        self.dropout_layer = nn.Dropout(p=dropout)

        # Projection head (FF layers)
        proj_layers = int(proj_layers)
        if proj_layers <= 1:
            self.proj = nn.Linear(rnn_out, out_dims)
        else:
            if proj_hidden is None:
                proj_hidden = rnn_out
            layers: List[nn.Module] = []
            d_in = rnn_out
            for _ in range(proj_layers - 1):
                layers.append(nn.Linear(d_in, proj_hidden))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(p=dropout))
                d_in = proj_hidden
            layers.append(nn.Linear(d_in, out_dims))
            self.proj = nn.Sequential(*layers)

    def forward(self, feat):
        hidden, _ = self.lstm(feat)          # [T, B, H*(1 or 2)]
        if self.use_layer_norm:
            hidden = self.ln(hidden)
        hidden = self.dropout_layer(hidden)  # external dropout
        logits = self.proj(hidden)           # [T, B, V]
        return logits

