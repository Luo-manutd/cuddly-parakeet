import torch
import torch.nn as nn
import torch.nn.functional as F


class SimAM(nn.Module):
    def __init__(self, e_lambda=1e-4):
        super(SimAM, self).__init__()
        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):
        b, t, d = x.shape
        x_perm = x.permute(0, 2, 1)
        mu = x_perm.mean(dim=-1, keepdim=True)
        var = x_perm.var(dim=-1, keepdim=True)
        y = (x_perm - mu).pow(2) / (4 * (var + self.e_lambda)) + 0.5
        att = self.activaton(y)
        out = x_perm * att
        return out.permute(0, 2, 1)


class FreqGateAttention(nn.Module):
    """频域门控注意力 (FGA)：SimAM + 频带能量门控，全程无新参数"""

    def __init__(self, num_bands=3, e_lambda=1e-4):
        super(FreqGateAttention, self).__init__()
        self.K = num_bands
        self.sigmoid = nn.Sigmoid()
        self.e_lambda = e_lambda
        self.last_gate = None  # 可视化钩子 [B, D, K]

    def forward(self, x):
        B, T, D = x.shape
        x_perm = x.permute(0, 2, 1)  # [B, D, T]
        # 1. SimAM 时域能量项
        mu = x_perm.mean(dim=-1, keepdim=True)
        var = x_perm.var(dim=-1, keepdim=True)
        e_time = (x_perm - mu).pow(2) / (4 * (var + self.e_lambda)) + 0.5
        # 2. 频带全局门
        amp = torch.fft.rfft(x_perm, dim=-1).abs()
        F_bin = amp.shape[-1]
        edges = [round(F_bin * k / self.K) for k in range(self.K + 1)]
        band_energy = torch.stack(
            [amp[..., edges[k]:edges[k + 1]].mean(-1) for k in range(self.K)],
            dim=-1)
        g_freq = torch.softmax(
            band_energy / (band_energy.std(-1, keepdim=True) + self.e_lambda),
            dim=-1)
        self.last_gate = g_freq.detach()
        # 3. 时间步频带归属
        band_signals = []
        for k in range(self.K):
            mask = torch.zeros_like(amp)
            mask[..., edges[k]:edges[k + 1]] = 1.0
            band_signals.append(torch.fft.irfft(amp * mask, n=T, dim=-1))
        band_sig = torch.stack(band_signals, dim=-1)
        share = band_sig.pow(2)
        share = share / (share.sum(-1, keepdim=True) + self.e_lambda)
        # 4. 频域权重调制 SimAM
        e_freq = torch.einsum('bdtk,bdk->bdt', share, g_freq)
        att = self.sigmoid(e_time) * e_freq * self.K
        return (x_perm * att).permute(0, 2, 1)


class GraphLearning(nn.Module):
    def __init__(self, num_nodes, hidden_dim=64):
        super(GraphLearning, self).__init__()
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, hidden_dim), requires_grad=True)
        self.nodevec2 = nn.Parameter(torch.randn(hidden_dim, num_nodes), requires_grad=True)

    def forward(self):
        adj = F.elu(torch.mm(self.nodevec1, self.nodevec2))
        adj = F.softmax(adj, dim=1)
        return adj


class CrossScaleBlock(nn.Module):
    def __init__(self, seq_len, in_dim, out_dim, dynamic_scale=False):
        super(CrossScaleBlock, self).__init__()
        self.seq_len = seq_len
        self.out_dim = out_dim
        self.pool2 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.pool4 = nn.AvgPool1d(kernel_size=4, stride=4)
        self.proj_in = nn.Linear(in_dim, out_dim)
        self.dynamic_scale = dynamic_scale
        if dynamic_scale:
            self.scale_gate = nn.Linear(3, 3)     # 动态门控
        else:
            self.fusion = nn.Linear(out_dim * 3, out_dim)  # 原固定融合
        self.time_graph = GraphLearning(seq_len)
        self.time_linear = nn.Linear(out_dim, out_dim)

    def forward(self, x):
        B, T, N = x.shape
        x_s1 = self.proj_in(x)
        x_perm = x.permute(0, 2, 1)
        x_s2 = self.proj_in(self.pool2(x_perm).permute(0, 2, 1))
        x_s3 = self.proj_in(self.pool4(x_perm).permute(0, 2, 1))
        x_s2_up = F.interpolate(x_s2.permute(0, 2, 1), size=T, mode='linear', align_corners=False).permute(0, 2, 1)
        x_s3_up = F.interpolate(x_s3.permute(0, 2, 1), size=T, mode='linear', align_corners=False).permute(0, 2, 1)

        if self.dynamic_scale:
            # 动态门控融合
            cat_scales = torch.stack([x_s1, x_s2_up, x_s3_up], dim=-1)  # [B, T, d, 3]
            gate_input = cat_scales.mean(dim=(1, 2))                     # [B, 3]
            gate = torch.softmax(self.scale_gate(gate_input), dim=-1)    # [B, 3]
            print("Gate Weights (Mean across batch):", gate.mean(dim=0).detach().numpy())
            gate = gate[:, None, None, :]
            h = (cat_scales * gate).sum(dim=-1)                          # [B, T, d]
        else:
            # 原固定融合
            h_fused = torch.cat([x_s1, x_s2_up, x_s3_up], dim=-1)
            h = self.fusion(h_fused)

        adj = self.time_graph()
        h_agg = torch.einsum('ts,bsd->btd', adj, h)
        out = self.time_linear(h_agg)
        return F.gelu(out)


class CrossVariableBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(CrossVariableBlock, self).__init__()
        self.var_graph = GraphLearning(in_dim)
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        adj = self.var_graph()
        x_agg = torch.einsum('bti,ij->btj', x, adj)
        out = self.linear(x_agg)
        return F.gelu(out)


class CoGNNLayer(nn.Module):
    def __init__(self, seq_len, in_dim, out_dim, dropout=0.1,
                 use_scale=True, use_var=True, use_simam=True, use_freqgate=False,dynamic_scale=False):
        super(CoGNNLayer, self).__init__()
        self.use_scale = use_scale
        self.use_var = use_var
        self.use_simam = use_simam
        if self.use_scale:
            self.scale_block = CrossScaleBlock(seq_len, in_dim, out_dim,dynamic_scale=dynamic_scale)
        else:
            self.scale_proj = nn.Linear(in_dim, out_dim)
        if self.use_var:
            self.var_block = CrossVariableBlock(in_dim, out_dim)
        else:
            self.var_proj = nn.Linear(in_dim, out_dim)
        if self.use_simam:
            if use_freqgate:
                self.simam = FreqGateAttention()
            else:
                self.simam = SimAM()
        print(f"  [FGA-check] layer gate: "
              f"{type(self.simam).__name__}")
        self.gate = nn.Linear(out_dim * 2, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        if self.use_scale:
            h_time = self.scale_block(x)
        else:
            h_time = self.scale_proj(x)
        if self.use_var:
            h_var = self.var_block(x)
        else:
            h_var = self.var_proj(x)
        cat = torch.cat([h_time, h_var], dim=-1)
        g = torch.sigmoid(self.gate(cat))
        h_fused = g * h_time + (1 - g) * h_var
        if self.use_simam:
            h_att = self.simam(h_fused)
        else:
            h_att = h_fused
        res = self.res_proj(x)
        out = self.norm(h_att + self.dropout(res))
        return out


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        self.e_layers = configs.e_layers
        self.dropout = configs.dropout
        self.use_scale = getattr(configs, 'use_scale', True)
        self.use_var = getattr(configs, 'use_var', True)
        self.use_simam = getattr(configs, 'use_simam', True)
        self.layers = nn.ModuleList()
        self.use_freqgate = getattr(configs, 'use_freqgate', False)
        self.dynamic_scale = getattr(configs, 'dynamic_scale', False)
        self.layers.append(
            CoGNNLayer(self.seq_len, self.enc_in, self.d_model, self.dropout,
                       self.use_scale, self.use_var, self.use_simam, self.use_freqgate,self.dynamic_scale))
        for _ in range(self.e_layers - 1):
            self.layers.append(
                CoGNNLayer(self.seq_len, self.d_model, self.d_model, self.dropout,
                           self.use_scale, self.use_var, self.use_simam,self.use_freqgate,self.dynamic_scale))
        self.proj_out = nn.Linear(self.d_model, self.enc_in)
        self.proj_time = nn.Linear(self.seq_len, self.pred_len)
        # ★ 改动1/2：分位数头（默认关闭，--loss pinball 时由 exp_main 置位）
        self.quantile_mode = getattr(configs, 'quantile_mode', False)
        self.quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        if self.quantile_mode:
            self.proj_quantile = nn.Sequential(
                nn.Linear(self.d_model, self.d_model // 2),
                nn.GELU(),
                nn.Linear(self.d_model // 2, len(self.quantiles)),
            )
            self.proj_time_q = nn.Linear(self.seq_len, self.pred_len)
        # ============ Joint 多任务（路线C）============
        self.joint_mode = getattr(configs, 'joint_mode', False)
        self.wind_channel = getattr(configs, 'wind_channel', 3)
        self.gust_channel = getattr(configs, 'gust_channel', 7)

        if self.joint_mode:
            self.head_power = nn.Linear(1, 1)
            self.head_wind = nn.Linear(1, 1)
            self.head_gust = nn.Linear(1, 1)

    def forward(self, x, batch_x_mark=None, dec_inp=None, batch_y_mark=None):
        out = x
        for layer in self.layers:
            out = layer(out)
        out_feat = out 
        out = self.proj_out(out)
        out = out.permute(0, 2, 1)
        out = self.proj_time(out)
        out = out.permute(0, 2, 1)
        out = out + x[:, -1:, :]              # [B, pred_len, enc_in]

        # ============ Joint 多任务分支 ============
        if self.joint_mode:
            power = self.head_power(out[:, :, -1:])
            wind = self.head_wind(out[:, :, self.wind_channel:self.wind_channel + 1])
            gust = self.head_gust(out[:, :, self.gust_channel:self.gust_channel + 1])
            if self.quantile_mode:
                q_feat = out_feat.permute(0, 2, 1)     # [B, d_model, seq_len]
                q_feat = self.proj_time_q(q_feat)      # [B, d_model, pred_len]
                q_feat = q_feat.permute(0, 2, 1)       # [B, pred_len, d_model]
                q = self.proj_quantile(q_feat)         # [B, pred_len, 5]
                return power, wind, gust, q
            return power, wind, gust
        # ============ 原有分支 ============
        if self.quantile_mode:
            q_feat = out_feat.permute(0, 2, 1)
            q_feat = self.proj_time_q(q_feat)
            q_feat = q_feat.permute(0, 2, 1)
            out = self.proj_quantile(q_feat)
        return out
