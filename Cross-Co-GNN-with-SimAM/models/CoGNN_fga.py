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
    """
    频域门控注意力 (FreqGateAttention, FGA)
    在 SimAM 神经能量注意力的基础上引入频带能量门控，四步：
      1. rfft 取幅值谱，划分 K 个频带（K=3 对齐 CrossScaleBlock 的三个池化尺度）
      2. 各频带能量 softmax 归一 → 通道级"频带全局门"（该通道当前该信任哪个频带）
      3. 各频带带限重构 → 每个时间步的"频带归属"（该时间步被哪个频带主导）
      4. 全局门 × 局部归属 → 时间步级频域权重，调制 SimAM 能量项
    设计约束：全程无新参数；关闭时退化为与原版 SimAM 逐算子一致的分支。
    """
    def __init__(self, num_bands=3, e_lambda=1e-4):
        super(FreqGateAttention, self).__init__()
        self.K = num_bands
        self.sigmoid = nn.Sigmoid()
        self.e_lambda = e_lambda
        self.last_gate = None  # 可视化钩子：forward 后存 [B, D, K]，论文分析图数据源

    def forward(self, x):
        B, T, D = x.shape
        x_perm = x.permute(0, 2, 1)                                # [B, D, T]

        # ---- 1. SimAM 时域能量项（原样保留，保证血统可溯） ----
        mu = x_perm.mean(dim=-1, keepdim=True)                     # [B, D, 1]
        var = x_perm.var(dim=-1, keepdim=True)                     # [B, D, 1]
        e_time = (x_perm - mu).pow(2) / (4 * (var + self.e_lambda)) + 0.5

        # ---- 2. 频带全局门：FFT → 分带能量 → softmax ----
        amp = torch.fft.rfft(x_perm, dim=-1).abs()                 # [B, D, F], F=T//2+1
        F_bin = amp.shape[-1]
        edges = [round(F_bin * k / self.K) for k in range(self.K + 1)]  # 均匀切 K 段
        band_energy = torch.stack(
            [amp[..., edges[k]:edges[k + 1]].mean(-1) for k in range(self.K)],
            dim=-1)                                                # [B, D, K]
        g_freq = torch.softmax(
            band_energy / (band_energy.std(-1, keepdim=True) + self.e_lambda),
            dim=-1)                                                # [B, D, 3]∈(0,1)
        self.last_gate = g_freq.detach()

        # ---- 3. 时间步的频带归属：带限重构 → 局部能量占比 ----
        band_signals = []
        for k in range(self.K):
            mask = torch.zeros_like(amp)
            mask[..., edges[k]:edges[k + 1]] = 1.0
            band_signals.append(torch.fft.irfft(amp * mask, n=T, dim=-1))
        band_sig = torch.stack(band_signals, dim=-1)               # [B, D, T, K]
        share = band_sig.pow(2)
        share = share / (share.sum(-1, keepdim=True) + self.e_lambda)      # [B,D,T,K]

        # ---- 4. 频域权重调制 SimAM ----
        e_freq = torch.einsum('bdtk,bdk->bdt', share, g_freq)      # [B, D, T] ∈ (0,1)
        att = self.sigmoid(e_time) * e_freq * self.K               # ×K 回到均值≈1量级
        return (x_perm * att).permute(0, 2, 1)                     # [B, T, D]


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
    def __init__(self, seq_len, in_dim, out_dim):
        super(CrossScaleBlock, self).__init__()
        self.seq_len = seq_len
        self.out_dim = out_dim
        self.pool2 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.pool4 = nn.AvgPool1d(kernel_size=4, stride=4)
        self.proj_in = nn.Linear(in_dim, out_dim)
        self.fusion = nn.Linear(out_dim * 3, out_dim)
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
                 use_scale=True, use_var=True, use_simam=True,use_freqgate=False):  # 新增开关
        super(CoGNNLayer, self).__init__()
        self.use_scale = use_scale
        self.use_var = use_var
        self.use_simam = use_simam

        # 动态初始化
        if self.use_scale:
            self.scale_block = CrossScaleBlock(seq_len, in_dim, out_dim)
        else:
            self.scale_proj = nn.Linear(in_dim, out_dim)  # 替代层，保持维度一致

        if self.use_var:
            self.var_block = CrossVariableBlock(in_dim, out_dim)
        else:
            self.var_proj = nn.Linear(in_dim, out_dim)

        if self.use_simam:
            if use_freqgate:
                self.simam = FreqGateAttention()
            else:
                self.simam = SimAM()


        self.gate = nn.Linear(out_dim * 2, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        # 1. Temporal Branch
        if self.use_scale:
            h_time = self.scale_block(x)
        else:
            h_time = self.scale_proj(x)

        # 2. Variable Branch
        if self.use_var:
            h_var = self.var_block(x)
        else:
            h_var = self.var_proj(x)

        # Fusion
        cat = torch.cat([h_time, h_var], dim=-1)
        g = torch.sigmoid(self.gate(cat))
        h_fused = g * h_time + (1 - g) * h_var

        # 3. Attention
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

        # 读取配置开关，默认全部开启
        self.use_scale = getattr(configs, 'use_scale', True)
        self.use_var = getattr(configs, 'use_var', True)
        self.use_simam = getattr(configs, 'use_simam', True)

        self.layers = nn.ModuleList()
        # Encoder Layer 1
        self.use_freqgate = getattr(configs, 'use_freqgate', False)
        self.layers.append(
            CoGNNLayer(self.seq_len, self.enc_in, self.d_model, self.dropout,
                       self.use_scale, self.use_var, self.use_simam,self.use_freqgate)
        )
        # Encoder Layer 2...
        for _ in range(self.e_layers - 1):
            self.layers.append(
                CoGNNLayer(self.seq_len, self.d_model, self.d_model, self.dropout,
                           self.use_scale, self.use_var, self.use_simam,self.use_freqgate)
            )

        self.proj_out = nn.Linear(self.d_model, self.enc_in)
        self.proj_time = nn.Linear(self.seq_len, self.pred_len)
        # ============ 分位数头 ============
        self.quantile_mode = getattr(configs, 'quantile_mode', False)
        self.quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        if self.quantile_mode:
            self.proj_quantile = nn.Sequential(
                nn.Linear(self.d_model, self.d_model // 2),
                nn.GELU(),
                nn.Linear(self.d_model // 2, len(self.quantiles)),
            )
            self.proj_time_q = nn.Linear(self.seq_len, self.pred_len)
        # ============ Joint 多任务 ============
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
        out_feat = out                          # [B, seq_len, d_model]
        out = self.proj_out(out)
        out = out.permute(0, 2, 1)
        out = self.proj_time(out)
        out = out.permute(0, 2, 1)
        out = out + x[:, -1:, :]                # [B, pred_len, enc_in]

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
