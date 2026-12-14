# 文件路径: models/MTGNN.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphLearning(nn.Module):
    def __init__(self, num_nodes, k, dim):
        super(GraphLearning, self).__init__()
        self.num_nodes = num_nodes
        self.k = k
        self.emb1 = nn.Embedding(num_nodes, dim)
        self.emb2 = nn.Embedding(num_nodes, dim)
        self.lin1 = nn.Linear(dim, dim)
        self.lin2 = nn.Linear(dim, dim)

    def forward(self, idx):
        nodevec1 = torch.tanh(3 * self.lin1(self.emb1(idx)))
        nodevec2 = torch.tanh(3 * self.lin2(self.emb2(idx)))
        a = torch.mm(nodevec1, nodevec2.transpose(1, 0)) - torch.mm(nodevec2, nodevec1.transpose(1, 0))
        adj = F.relu(torch.tanh(3 * a))
        mask = torch.zeros(idx.size(0), idx.size(0)).to(adj.device)
        if self.k is not None:
            mask.fill_(float('0'))
            s1, t1 = adj.topk(min(self.k, self.num_nodes), 1)
            mask.scatter_(1, t1, s1.fill_(1))
        adj = adj * mask
        return adj


class MixProp(nn.Module):
    def __init__(self, c_in, c_out, gcn_depth, dropout, alpha):
        super(MixProp, self).__init__()
        self.nconv = nn.Linear(c_in, c_out)
        self.gcn_depth = gcn_depth
        self.alpha = alpha

    def forward(self, x, adj):
        h = x
        out = [h]
        a = adj + torch.eye(adj.size(0)).to(x.device)
        d = a.sum(1)
        a = a / d.view(-1, 1)
        for i in range(self.gcn_depth):
            h = self.alpha * x + (1 - self.alpha) * torch.einsum('ij,btjd->btid', a, self.nconv(h))
            out.append(h)
        return torch.cat(out, dim=-1)


class DilatedInception(nn.Module):
    def __init__(self, cin, cout, kernel_set, dilation_factor):
        super(DilatedInception, self).__init__()
        self.tconv = nn.ModuleList()
        self.cout_per_conv = int(cout / len(kernel_set))
        for kern in kernel_set:
            padding = (kern - 1) * dilation_factor
            self.tconv.append(
                nn.Conv2d(cin, self.cout_per_conv, (1, kern), dilation=(1, dilation_factor), padding=(0, padding)))

    def forward(self, input):
        x = []
        for i in range(len(self.tconv)):
            x.append(self.tconv[i](input)[..., :input.size(3)])
        return torch.cat(x, dim=1)


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.graph_learner = GraphLearning(configs.enc_in, configs.subgraph_size, configs.node_dim)
        self.tcn1 = DilatedInception(1, configs.d_model, kernel_set=[2, 3, 6, 7], dilation_factor=1)
        self.mix_prop1 = MixProp(configs.d_model, configs.d_model, configs.gcn_depth, configs.dropout, 0.2)
        d_mix = configs.d_model * (configs.gcn_depth + 1)

        # --- FIX: Correct LayerNorm definition ---
        # It should normalize over the feature dimension (d_mix)
        self.norm1 = nn.LayerNorm(d_mix)
        # --- End of FIX ---

        self.output_proj1 = nn.Linear(configs.seq_len, configs.pred_len)
        self.output_proj2 = nn.Linear(d_mix, 128)
        self.final_proj = nn.Linear(128, configs.c_out)

    def forward(self, x):
        # x: [B, T, N]
        adj = self.graph_learner(torch.arange(x.shape[2]).to(x.device))
        x = x.permute(0, 2, 1).unsqueeze(1)  # [B, 1, N, T]
        x = self.tcn1(x)  # [B, D, N, T]
        x = x.permute(0, 3, 2, 1)  # [B, T, N, D]
        x = self.mix_prop1(x, adj)  # [B, T, N, D_mix]

        # --- FIX: Correct LayerNorm application ---
        x = self.norm1(x)  # [B, T, N, D_mix]
        # --- End of FIX ---

        x = self.output_proj1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)  # [B, Pred_len, N, D_mix]
        x = F.relu(self.output_proj2(x))  # [B, Pred_len, N, 128]
        # Average over nodes before final projection
        x = x.mean(dim=2)  # [B, Pred_len, 128]
        x = self.final_proj(x)  # [B, Pred_len, c_out]
        return x
