# sparsity_eval.py — 路线A: adj top-k；路线B: nodevec SVD 降秩
import time, types
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from data_provider.data_factory import data_provider
from cross_site_eval import base_args, find_ckpt, STATIONS
from models.CoGNN import Model

KEEP  = [0.5, 0.2, 0.1, 0.05, 0.01]      # 路线A保留比例
RANKS = [32, 16, 8, 4]                    # 路线B秩（原秩64）
SRC, TGT= 'L1', 'L1'
SEED=[2024,2025,2026]         # 主曲线：L1 原位单种子
OUT = 'sparsity_curve.csv'

def collect_data(csv):
    ds, dl = data_provider(base_args(csv), 'test')
    X, XM, Y, YM = [], [], [], []
    for bx, bxm, by, bym in dl:
        X.append(bx); XM.append(bxm); Y.append(by); YM.append(bym)
    return tuple(torch.cat(t).float() for t in (X, XM, Y, YM))

def load_model(seed):                       # ← 改：接收 seed
    args = base_args(STATIONS[TGT])
    m = Model(args).float()
    p = find_ckpt(SRC, seed)                # ← 改：SEED → seed
    try:
        s = torch.load(p, map_location='cpu', weights_only=True)
    except Exception:
        s = torch.load(p, map_location='cpu', weights_only=False)
    if isinstance(s, dict) and 'model' in s and 'epoch' in s:
        s = s['model']
    m.load_state_dict(s); m.eval()
    return m, args


def graphs(model):
    for li, layer in enumerate(model.layers):
        yield f'L{li}.time', layer.scale_block.time_graph
        yield f'L{li}.var',  layer.var_block.var_graph

def apply_topk(model, keep):
    """路线A：静态 adj 全局 top-k 掩码 + 每列保底1条边（列归一不可整列剪空）"""
    tot_nnz = tot = 0
    for name, g in graphs(model):
        adj = g.forward()                                   # [n,n] 静态
        k = max(adj.shape[1], int(adj.numel() * keep))      # 保底：每列≥1
        thresh = adj.flatten().kthvalue(adj.numel() - k + 1).values
        mask = (adj >= thresh).float()
        mask = mask + (mask.sum(dim=0, keepdim=True) == 0).float()  # 空列补最大边
        nnz = int(mask.sum()); tot_nnz += nnz; tot += adj.numel()
        def fwd(self, adj=adj, mask=mask):
            return adj * mask
        g.forward = types.MethodType(fwd, g)
    return tot_nnz / tot

def apply_lowrank(model, r):
    """路线B：nodevec 积矩阵 SVD 截断到秩 r（结构化，稠密算子直接提速）"""
    ratio = 0.0
    for name, g in graphs(model):
        M = g.nodevec1 @ g.nodevec2
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        A = U[:, :r] * S[:r]; B = Vh[:r, :]                 # [n,r]@[r,n]
        def fwd(self, A=A, B=B):
            return F.softmax(F.elu(A @ B), dim=1)
        g.forward = types.MethodType(fwd, g)
        ratio = (A.numel()+B.numel()) / (g.nodevec1.numel()+g.nodevec2.numel())
    return ratio

@torch.no_grad()
def evaluate(model, args, X, XM, Y, YM, bs=256):
    P, T = [], []
    for i in range(0, X.shape[0], bs):
        bx, bxm, by, bym = X[i:i+bs], XM[i:i+bs], Y[i:i+bs], YM[i:i+bs]
        dec = torch.cat([by[:, :args.label_len],
                         torch.zeros(by.shape[0], args.pred_len, by.shape[2])], 1)
        P.append(model(bx, bxm, dec, bym)[:, -args.pred_len:, -1])
        T.append(by[:, -args.pred_len:, -1])
    p, t = torch.cat(P).numpy(), torch.cat(T).numpy()
    return float(np.sqrt(((p-t)**2).mean())), float(np.abs(p-t).mean())

@torch.no_grad()
def latency(model, args, X, XM, Y, YM, bs=32, warm=10, iters=50):
    bx, bxm, by, bym = X[:bs], XM[:bs], Y[:bs], YM[:bs]
    dec = torch.cat([by[:, :args.label_len],
                     torch.zeros(bs, args.pred_len, by.shape[2])], 1)
    for _ in range(warm): model(bx, bxm, dec, bym)
    t0 = time.perf_counter()
    for _ in range(iters): model(bx, bxm, dec, bym)
    return (time.perf_counter() - t0) / iters * 1000

def main():
    X, XM, Y, YM = collect_data(STATIONS[TGT])   # 数据只收集一次（循环外）
    rows = []
    for SEED in [2024, 2025, 2026]:              # ← 就是这个循环，新增的
        print(f"\n===== seed = {SEED} =====")
        model, args = load_model(SEED)
        base = {k: v.clone() for k, v in model.state_dict().items()}

        rmse, mae = evaluate(model, args, X, XM, Y, YM)
        ms = latency(model, args, X, XM, Y, YM)
        rows.append(dict(seed=SEED, mode='baseline', level=1.0,
                         rmse=rmse, mae=mae, ms=ms))
        print(f"baseline RMSE={rmse:.4f} {ms:.1f}ms")

        for keep in KEEP:                        # 路线A
            model.load_state_dict(base); model.eval()
            ratio = apply_topk(model, keep)
            rmse, mae = evaluate(model, args, X, XM, Y, YM)
            ms = latency(model, args, X, XM, Y, YM)
            rows.append(dict(seed=SEED, mode='adj_topk', level=keep,
                             rmse=rmse, mae=mae, sparsity=1-ratio, ms=ms))
            print(f"top-k keep={keep} RMSE={rmse:.4f} 剩余边={ratio:.1%} {ms:.1f}ms")

        for r in RANKS:                          # 路线B
            model.load_state_dict(base); model.eval()
            ratio = apply_lowrank(model, r)
            rmse, mae = evaluate(model, args, X, XM, Y, YM)
            ms = latency(model, args, X, XM, Y, YM)
            rows.append(dict(seed=SEED, mode='nodevec_rank', level=r/64,
                             rmse=rmse, mae=mae, sparsity=1-ratio, ms=ms))
            print(f"rank r={r}/64 RMSE={rmse:.4f} 参数比={ratio:.1%} {ms:.1f}ms")

        del model                                # 释放，再载下一个种子

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)                  # 30 行明细
    agg = df.groupby(['mode', 'level'])[['rmse', 'mae', 'ms']].agg(['mean', 'std'])
    agg.to_csv('sparsity_summary.csv')           # 均值±std，论文用这张
    print("\n===== 3 seed 汇总（mean±std）=====")
    print(agg.round(4))
    print(f"完成 → {OUT} / sparsity_summary.csv")


if __name__ == '__main__':
    main()
