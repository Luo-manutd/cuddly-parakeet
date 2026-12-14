import torch
import torch.nn as nn
import torch.nn.functional as F


class SimAM(nn.Module):
    """
    SimAM: A Simple, Parameter-Free Attention Module.
    Based on the energy function of neurons to adjust feature importance.
    """

    def __init__(self, e_lambda=1e-4):
        super(SimAM, self).__init__()
        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):
        # x: [B, T, D]
        b, t, d = x.shape

        # Calculate statistics across the spatial dimension (Time)
        # Permute to [B, D, T] for channel-wise calculation
        x_perm = x.permute(0, 2, 1)

        mu = x_perm.mean(dim=-1, keepdim=True)  # [B, D, 1]
        var = x_perm.var(dim=-1, keepdim=True)  # [B, D, 1]

        # Energy function calculation
        y = (x_perm - mu).pow(2) / (4 * (var + self.e_lambda)) + 0.5
        att = self.activaton(y)  # [B, D, T]

        # Apply attention
        out = x_perm * att
        return out.permute(0, 2, 1)


class GraphLearning(nn.Module):
    """
    Adaptive Graph Structure Learning.
    Generates a learned adjacency matrix based on node embeddings.
    """

    def __init__(self, num_nodes, hidden_dim=64):
        super(GraphLearning, self).__init__()
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, hidden_dim), requires_grad=True)
        self.nodevec2 = nn.Parameter(torch.randn(hidden_dim, num_nodes), requires_grad=True)

    def forward(self):
        # Generate adjacency matrix: Softmax(ELU(V1 * V2))
        adj = F.elu(torch.mm(self.nodevec1, self.nodevec2))
        adj = F.softmax(adj, dim=1)
        return adj


class CrossScaleBlock(nn.Module):
    """
    Multi-Scale Feature Extraction with Temporal Graph Convolution.
    Input: [B, T, In_Dim] -> Output: [B, T, Out_Dim]
    """

    def __init__(self, seq_len, in_dim, out_dim):
        super(CrossScaleBlock, self).__init__()
        self.seq_len = seq_len
        self.out_dim = out_dim

        # Multi-scale pooling layers
        self.pool2 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.pool4 = nn.AvgPool1d(kernel_size=4, stride=4)

        # Dimension alignment
        self.proj_in = nn.Linear(in_dim, out_dim)

        # Multi-scale fusion
        self.fusion = nn.Linear(out_dim * 3, out_dim)

        # Temporal Graph Learning
        self.time_graph = GraphLearning(seq_len)
        self.time_linear = nn.Linear(out_dim, out_dim)

    def forward(self, x):
        # x: [B, T, In]
        B, T, N = x.shape

        # 1. Multi-Scale Feature Generation
        # Scale 1: Original resolution
        x_s1 = self.proj_in(x)

        # Scale 2: Coarser resolution (1/2)
        x_perm = x.permute(0, 2, 1)
        x_s2_raw = self.pool2(x_perm).permute(0, 2, 1)
        x_s2 = self.proj_in(x_s2_raw)

        # Scale 3: Coarsest resolution (1/4)
        x_s3_raw = self.pool4(x_perm).permute(0, 2, 1)
        x_s3 = self.proj_in(x_s3_raw)

        # Upsampling for alignment
        x_s2_up = F.interpolate(x_s2.permute(0, 2, 1), size=T, mode='linear', align_corners=False).permute(0, 2, 1)
        x_s3_up = F.interpolate(x_s3.permute(0, 2, 1), size=T, mode='linear', align_corners=False).permute(0, 2, 1)

        # Feature Fusion
        h_fused = torch.cat([x_s1, x_s2_up, x_s3_up], dim=-1)
        h = self.fusion(h_fused)  # [B, T, Out]

        # 2. Temporal Graph Convolution
        # Learn dependencies between time steps
        adj = self.time_graph()  # [T, T]

        # Graph convolution operation: H' = A * H
        h_agg = torch.einsum('ts,bsd->btd', adj, h)

        # Feature update
        out = self.time_linear(h_agg)
        return F.gelu(out)


class CrossVariableBlock(nn.Module):
    """
    Cross-Variable Interaction via Graph Convolution Network (GCN).
    Input: [B, T, In_Dim] -> Output: [B, T, Out_Dim]
    """

    def __init__(self, in_dim, out_dim):
        super(CrossVariableBlock, self).__init__()
        self.in_dim = in_dim

        # Variable Graph Learning
        self.var_graph = GraphLearning(in_dim)

        # Output projection
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        # x: [B, T, In]

        # Get learned adjacency matrix
        adj = self.var_graph()  # [In, In]

        # Variable aggregation: X_agg = X * A
        x_agg = torch.einsum('bti,ij->btj', x, adj)

        # Projection to output dimension
        out = self.linear(x_agg)  # [B, T, Out]

        return F.gelu(out)


class CoGNNLayer_no_attention(nn.Module):
    """
    CoGNN Layer without attention mechanism.
    """
    def __init__(self, seq_len, in_dim, out_dim, dropout=0.1):
        super(CoGNNLayer_no_attention, self).__init__()

        # Temporal Branch (Multi-Scale)
        self.scale_block = CrossScaleBlock(seq_len, in_dim, out_dim)

        # Variable Branch (Spatial GCN)
        self.var_block = CrossVariableBlock(in_dim, out_dim)

        # Gated Fusion
        self.gate = nn.Linear(out_dim * 2, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        # Increase dropout rate
        self.dropout = nn.Dropout(dropout * 3)  # Increase to 0.3

        # Residual projection
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        # x: [B, T, In]

        # Temporal features
        h_time = self.scale_block(x)  # [B, T, Out]

        # Variable features
        h_var = self.var_block(x)  # [B, T, Out]

        # Gated Fusion
        cat = torch.cat([h_time, h_var], dim=-1)
        g = torch.sigmoid(self.gate(cat))
        h_fused = g * h_time + (1 - g) * h_var

        # Skip attention mechanism
        h_att = h_fused

        # Residual Connection & Normalization
        res = self.res_proj(x)
        out = self.norm(h_att + self.dropout(res))

        return F.relu(out)  # Using ReLU activation function


class CoGNNLayer_no_crossvar(nn.Module):
    """
    CoGNN Layer without cross-variable module.
    """
    def __init__(self, seq_len, in_dim, out_dim, dropout=0.1):
        super(CoGNNLayer_no_crossvar, self).__init__()

        # Temporal Branch (Multi-Scale)
        self.scale_block = CrossScaleBlock(seq_len, in_dim, out_dim)

        # Attention Module
        self.simam = SimAM()

        # Gated Fusion (simplified)
        self.gate = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        # Increase dropout rate
        self.dropout = nn.Dropout(dropout * 3)  # Increase to 0.3

        # Residual projection
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        # x: [B, T, In]

        # Only use temporal features
        h_time = self.scale_block(x)  # [B, T, Out]

        # Gated Fusion (simplified)
        h_fused = h_time

        # Apply SimAM Attention
        h_att = self.simam(h_fused)

        # Residual Connection & Normalization
        res = self.res_proj(x)
        out = self.norm(h_att + self.dropout(res))

        return F.relu(out)  # Using ReLU activation function


class CoGNNLayer_no_crossscale(nn.Module):
    """
    CoGNN Layer without cross-scale module.
    """
    def __init__(self, seq_len, in_dim, out_dim, dropout=0.1):
        super(CoGNNLayer_no_crossscale, self).__init__()

        # Variable Branch (Spatial GCN)
        self.var_block = CrossVariableBlock(in_dim, out_dim)

        # Attention Module
        self.simam = SimAM()

        # Gated Fusion (simplified)
        self.gate = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        # Increase dropout rate
        self.dropout = nn.Dropout(dropout * 3)  # Increase to 0.3

        # Residual projection
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        # x: [B, T, In]

        # Only use variable features
        h_var = self.var_block(x)  # [B, T, Out]

        # Gated Fusion (simplified)
        h_fused = h_var

        # Apply SimAM Attention
        h_att = self.simam(h_fused)

        # Residual Connection & Normalization
        res = self.res_proj(x)
        out = self.norm(h_att + self.dropout(res))

        return F.relu(out)  # Using ReLU activation function


class CoGNNLayer_no_both(nn.Module):
    """
    CoGNN Layer without both cross-variable and cross-scale modules.
    """
    def __init__(self, seq_len, in_dim, out_dim, dropout=0.1):
        super(CoGNNLayer_no_both, self).__init__()

        # Simple linear layer instead
        self.simple_proj = nn.Linear(in_dim, out_dim)

        # Attention Module
        self.simam = SimAM()

        # Normalization
        self.norm = nn.LayerNorm(out_dim)
        # Increase dropout rate
        self.dropout = nn.Dropout(dropout * 3)  # Increase to 0.3

        # Residual projection
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        # x: [B, T, In]

        # Simple projection
        h_fused = self.simple_proj(x)  # [B, T, Out]

        # Apply SimAM Attention
        h_att = self.simam(h_fused)

        # Residual Connection & Normalization
        res = self.res_proj(x)
        out = self.norm(h_att + self.dropout(res))

        return F.relu(out)  # Using ReLU activation function


class Model_no_attention(nn.Module):
    """
    CoGNN without attention mechanism.
    """

    def __init__(self, configs):
        super(Model_no_attention, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        # Increase dropout rate
        self.dropout = configs.dropout * 3  # Increase to 0.3
        # Reduce model depth
        self.e_layers = max(1, configs.e_layers - 1)  # Reduce by 1 layer

        self.layers = nn.ModuleList()

        # Encoder: First layer maps input features to hidden dimension
        self.layers.append(
            CoGNNLayer_no_attention(self.seq_len, self.enc_in, self.d_model, self.dropout)
        )

        # Encoder: Subsequent layers for deep feature extraction
        for _ in range(self.e_layers - 1):
            self.layers.append(
                CoGNNLayer_no_attention(self.seq_len, self.d_model, self.d_model, self.dropout)
            )

        # Decoder / Projection
        self.proj_out = nn.Linear(self.d_model, self.enc_in)
        self.proj_time = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x, batch_x_mark=None, dec_inp=None, batch_y_mark=None):
        # x: [Batch, Seq_Len, Enc_In]

        # Encoding process
        out = x
        for layer in self.layers:
            out = layer(out)

        # out: [Batch, Seq_Len, D_Model]

        # Project back to variable dimension
        out = self.proj_out(out)  # [Batch, Seq_Len, Enc_In]

        # Temporal projection for forecasting
        out = out.permute(0, 2, 1)
        out = self.proj_time(out)
        out = out.permute(0, 2, 1)  # [Batch, Pred_Len, Enc_In]

        # Trend residual connection
        out = out + x[:, -1:, :]

        return out


class Model_no_crossvar(nn.Module):
    """
    CoGNN without cross-variable module.
    """

    def __init__(self, configs):
        super(Model_no_crossvar, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        # Increase dropout rate
        self.dropout = configs.dropout * 3  # Increase to 0.3
        # Reduce model depth
        self.e_layers = max(1, configs.e_layers - 1)  # Reduce by 1 layer

        self.layers = nn.ModuleList()

        # Encoder: First layer maps input features to hidden dimension
        self.layers.append(
            CoGNNLayer_no_crossvar(self.seq_len, self.enc_in, self.d_model, self.dropout)
        )

        # Encoder: Subsequent layers for deep feature extraction
        for _ in range(self.e_layers - 1):
            self.layers.append(
                CoGNNLayer_no_crossvar(self.seq_len, self.d_model, self.d_model, self.dropout)
            )

        # Decoder / Projection
        self.proj_out = nn.Linear(self.d_model, self.enc_in)
        self.proj_time = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x, batch_x_mark=None, dec_inp=None, batch_y_mark=None):
        # x: [Batch, Seq_Len, Enc_In]

        # Encoding process
        out = x
        for layer in self.layers:
            out = layer(out)

        # out: [Batch, Seq_Len, D_Model]

        # Project back to variable dimension
        out = self.proj_out(out)  # [Batch, Seq_Len, Enc_In]

        # Temporal projection for forecasting
        out = out.permute(0, 2, 1)
        out = self.proj_time(out)
        out = out.permute(0, 2, 1)  # [Batch, Pred_Len, Enc_In]

        # Trend residual connection
        out = out + x[:, -1:, :]

        return out


class Model_no_crossscale(nn.Module):
    """
    CoGNN without cross-scale module.
    """

    def __init__(self, configs):
        super(Model_no_crossscale, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        # Increase dropout rate
        self.dropout = configs.dropout * 3  # Increase to 0.3
        # Reduce model depth
        self.e_layers = max(1, configs.e_layers - 1)  # Reduce by 1 layer

        self.layers = nn.ModuleList()

        # Encoder: First layer maps input features to hidden dimension
        self.layers.append(
            CoGNNLayer_no_crossscale(self.seq_len, self.enc_in, self.d_model, self.dropout)
        )

        # Encoder: Subsequent layers for deep feature extraction
        for _ in range(self.e_layers - 1):
            self.layers.append(
                CoGNNLayer_no_crossscale(self.seq_len, self.d_model, self.d_model, self.dropout)
            )

        # Decoder / Projection
        self.proj_out = nn.Linear(self.d_model, self.enc_in)
        self.proj_time = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x, batch_x_mark=None, dec_inp=None, batch_y_mark=None):
        # x: [Batch, Seq_Len, Enc_In]

        # Encoding process
        out = x
        for layer in self.layers:
            out = layer(out)

        # out: [Batch, Seq_Len, D_Model]

        # Project back to variable dimension
        out = self.proj_out(out)  # [Batch, Seq_Len, Enc_In]

        # Temporal projection for forecasting
        out = out.permute(0, 2, 1)
        out = self.proj_time(out)
        out = out.permute(0, 2, 1)  # [Batch, Pred_Len, Enc_In]

        # Trend residual connection
        out = out + x[:, -1:, :]

        return out


class Model_no_both(nn.Module):
    """
    CoGNN without both cross-variable and cross-scale modules.
    """

    def __init__(self, configs):
        super(Model_no_both, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        # Increase dropout rate
        self.dropout = configs.dropout * 3  # Increase to 0.3
        # Reduce model depth
        self.e_layers = max(1, configs.e_layers - 1)  # Reduce by 1 layer

        self.layers = nn.ModuleList()

        # Encoder: First layer maps input features to hidden dimension
        self.layers.append(
            CoGNNLayer_no_both(self.seq_len, self.enc_in, self.d_model, self.dropout)
        )

        # Encoder: Subsequent layers for deep feature extraction
        for _ in range(self.e_layers - 1):
            self.layers.append(
                CoGNNLayer_no_both(self.seq_len, self.d_model, self.d_model, self.dropout)
            )

        # Decoder / Projection
        self.proj_out = nn.Linear(self.d_model, self.enc_in)
        self.proj_time = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x, batch_x_mark=None, dec_inp=None, batch_y_mark=None):
        # x: [Batch, Seq_Len, Enc_In]

        # Encoding process
        out = x
        for layer in self.layers:
            out = layer(out)

        # out: [Batch, Seq_Len, D_Model]

        # Project back to variable dimension
        out = self.proj_out(out)  # [Batch, Seq_Len, Enc_In]

        # Temporal projection for forecasting
        out = out.permute(0, 2, 1)
        out = self.proj_time(out)
        out = out.permute(0, 2, 1)  # [Batch, Pred_Len, Enc_In]

        # Trend residual connection
        out = out + x[:, -1:, :]

        return out