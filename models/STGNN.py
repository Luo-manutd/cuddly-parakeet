# 文件路径: models/STGNN.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class GraphLearning(nn.Module):
    def __init__(self, num_nodes, hidden_dim=64):
        super(GraphLearning, self).__init__()
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, hidden_dim))
        self.nodevec2 = nn.Parameter(torch.randn(hidden_dim, num_nodes))
    def forward(self):
        adj = F.elu(torch.mm(self.nodevec1, self.nodevec2))
        return F.softmax(adj, dim=1)

class TemporalConv(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3):
        super(TemporalConv, self).__init__()
        self.conv = nn.Conv2d(in_dim, out_dim * 2, (1, kernel_size), padding=(0, (kernel_size - 1) // 2))
    def forward(self, x):
        return F.glu(self.conv(x), dim=1)

class SpatialConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(SpatialConv, self).__init__()
        self.theta = nn.Parameter(torch.FloatTensor(in_dim, out_dim))
        nn.init.kaiming_uniform_(self.theta, a=math.sqrt(5))

    def forward(self, x, adj):
        # x shape: [Batch, Channel, Node, Time]
        # adj shape: [Node, Node]
        # --- FIX: Correct the einsum operation for Spatial Graph Convolution ---
        # 1. Apply graph convolution (adj) on the node dimension
        x_g = torch.einsum("ij,bcjt->bcit", adj, x)
        # 2. Apply feature transformation (theta) on the channel dimension
        # x_g shape is [B, C, N, T]. We need to multiply C with theta's input dimension.
        # Permute to bring Channel to the last for matmul: [B, N, T, C]
        x_g = x_g.permute(0, 2, 3, 1)
        # Matmul: [B, N, T, C] @ [C_in, C_out] -> [B, N, T, C_out]
        out = torch.matmul(x_g, self.theta)
        # Permute back to [B, C_out, N, T]
        return out.permute(0, 3, 1, 2)
        # --- End of FIX ---

class STConvBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_nodes, seq_len, dropout):
        super(STConvBlock, self).__init__()
        self.tcn1 = TemporalConv(in_dim, hidden_dim)
        self.scn = SpatialConv(hidden_dim, hidden_dim)
        self.tcn2 = TemporalConv(hidden_dim, out_dim)
        self.norm = nn.LayerNorm([out_dim, num_nodes, seq_len])
        self.dropout = nn.Dropout(dropout)
    def forward(self, x, adj):
        residual = x
        x = self.tcn1(x)
        x = F.relu(self.scn(x, adj))
        x = self.tcn2(x)
        return self.norm(self.dropout(x) + residual)

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.graph_learner = GraphLearning(configs.enc_in)
        self.start_conv = nn.Conv2d(1, configs.d_model, (1, 1))
        self.st_blocks = nn.ModuleList([
            STConvBlock(configs.d_model, configs.d_model, configs.d_model, configs.enc_in, configs.seq_len, configs.dropout)
            for _ in range(configs.e_layers)
        ])
        self.end_conv = nn.Conv2d(configs.d_model, configs.pred_len, (1, configs.seq_len))
        self.final_proj = nn.Linear(configs.enc_in, configs.c_out)

    def forward(self, x):
        # x: [B, T, N]
        adj = self.graph_learner()
        x = x.permute(0, 2, 1).unsqueeze(1) # [B, 1, N, T]
        x = self.start_conv(x)
        for block in self.st_blocks:
            x = block(x, adj)
        x = self.end_conv(x).squeeze(3) # [B, Pred_Len, N]
        x = self.final_proj(x) # [B, Pred_Len, c_out]
        return x
