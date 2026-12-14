# 文件路径: models/ASTGNN.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SpatialAttention(nn.Module):
    def __init__(self, d_model):
        super(SpatialAttention, self).__init__()
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
    def forward(self, x):
        q = self.W_q(x)
        k = self.W_k(x)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(x.shape[-1])
        return torch.matmul(F.softmax(attn_scores, dim=-1), x)

class TemporalAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super(TemporalAttention, self).__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
    def forward(self, x):
        B, N, T, D = x.shape
        x, _ = self.attn(x.reshape(B * N, T, D), x.reshape(B * N, T, D), x.reshape(B * N, T, D))
        return x.reshape(B, N, T, D)

class ASTGNNBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super(ASTGNNBlock, self).__init__()
        self.spatial_attn = SpatialAttention(d_model)
        self.temporal_attn = TemporalAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.ReLU(), nn.Linear(d_model * 2, d_model))
    def forward(self, x):
        x = self.norm1(x + self.dropout(self.spatial_attn(x)))
        x = self.norm2(x + self.dropout(self.ffn(self.temporal_attn(x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3))))
        return x

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.input_proj = nn.Linear(1, configs.d_model)
        self.astgnn_layers = nn.ModuleList([ASTGNNBlock(configs.d_model, configs.n_heads, configs.dropout) for _ in range(configs.e_layers)])
        self.output_proj1 = nn.Linear(configs.d_model, configs.pred_len)
        self.final_proj = nn.Linear(configs.enc_in, configs.c_out)

    def forward(self, x):
        # x: [B, T, N]
        x = self.input_proj(x.unsqueeze(-1)) # [B, T, N, D]
        for layer in self.astgnn_layers:
            x = layer(x)
        x = x[:, -1, :, :] # Use last time step output: [B, N, D]
        x = self.output_proj1(x).permute(0, 2, 1) # [B, Pred, N]
        x = self.final_proj(x) # [B, Pred, c_out]
        return x
