import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """
    Positional encoding, introducing sequence position information to the model.
    """

    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class Model(nn.Module):
    """
    Transformer model for time series forecasting.
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model

        self.input_proj = nn.Linear(self.enc_in, self.d_model)
        self.pos_encoder = PositionalEncoding(self.d_model)

        encoder_layers = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=configs.n_heads,
            dropout=configs.dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=configs.e_layers)

        self.output_proj = nn.Linear(self.d_model * self.seq_len, self.pred_len * self.enc_in)

    def forward(self, x, batch_x_mark=None, dec_inp=None, batch_y_mark=None):
        # x: [B, T, N]

        # 1. Input projection and positional encoding
        x = self.input_proj(x)
        x = self.pos_encoder(x.permute(1, 0, 2)).permute(1, 0, 2)  # [B, T, D_Model]

        # 2. Transformer encoder
        output = self.transformer_encoder(x)  # [B, T, D_Model]

        # 3. Output projection
        output = output.reshape(output.shape[0], -1)
        output = self.output_proj(output)
        output = output.reshape(output.shape[0], self.pred_len, self.enc_in)

        return output
