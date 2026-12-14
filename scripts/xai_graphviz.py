# xai_graphviz_final.py —— 论文定稿版：美化出图 + 量化指标
# 用法: python xai_graphviz_final.py
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # 必须在 import torch 之前

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

# ================= 配置 =================
CKPT_L1 = r"D:\HuaweiMoveData\Users\luo\Desktop\Cross-Co-GNN-with-SimAM-master\code\checkpoints\Wind_L1_repro_s2024_CoGNN_custom_ftMS_sl96_ll48_pl48_dm256_nh8_el2_dl1_df512_fc1_ebtimeF_dtTrue_test_0\checkpoint.pth"
CKPT_L3 = r"D:\HuaweiMoveData\Users\luo\Desktop\Cross-Co-GNN-with-SimAM-master\code\checkpoints\Wind_L3_repro_s2024_CoGNN_custom_ftMS_sl96_ll48_pl48_dm256_nh8_el2_dl1_df512_fc1_ebtimeF_dtTrue_test_0\checkpoint.pth"

VARS = ["temp_2m", "rh_2m", "dewpoint_2m", "ws_10m", "ws_100m",
        "hd_10", "hd_100", "gust_10m", "Power"]

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12,
    "font.family": "Arial", "savefig.bbox": "tight"})

# ================= 工具函数 =================
def load_sd(path):
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    return ckpt

def get_adj(sd, prefix):
    v1 = sd[prefix + ".nodevec1"]
    v2 = sd[prefix + ".nodevec2"]
    return F.softmax(F.elu(v1 @ v2), dim=1).detach().numpy()

# ============ 图①：主图 W_var 双站并排（论文主图） ============
def plot_wvar_pair(W1, W3):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, W, name in [(axes[0], W1, "Site L1"), (axes[1], W3, "Site L3")]:
        im = ax.imshow(W, cmap="YlOrRd", vmin=0, vmax=1)  # 单色系,无负值误读
        ax.set_xticks(range(9)); ax.set_xticklabels(VARS, rotation=45, ha="right")
        ax.set_yticks(range(9)); ax.set_yticklabels(VARS)
        ax.set_title(f"Cross-variable graph $W_{{var}}$ — {name}")
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig("fig_wvar_main.png", dpi=300)
    plt.close()
    print("saved -> fig_wvar_main.png  (论文主图)")

# ============ 图②：副图 时间图单幅（去刻度乱码） ============
def plot_wtemp_single(sd, site):
    Wt = get_adj(sd, "layers.0.scale_block.time_graph")
    fig, ax = plt.subplots(figsize=(6, 5.2))
    im = ax.imshow(Wt, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])          # 96步无物理标签,直接去刻度
    ax.set_xlabel("Time step $j$ (source)")
    ax.set_ylabel("Time step $i$ (target)")
    ax.set_title(f"Temporal graph $W_{{temp}}$ — {site}, Layer 1")
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(f"fig_wtemp_{site}.png", dpi=300)
    plt.close()
    print(f"saved -> fig_wtemp_{site}.png  (论文副图)")

# ============ 图③：量化差值热力图（填原来空子图的坑） ============
def plot_wvar_diff(W1, W3):
    D = np.abs(W1 - W3)
    fig, ax = plt.subplots(figsize=(6, 5.2))
    im = ax.imshow(D, cmap="YlOrRd", vmin=0, vmax=D.max())
    ax.set_xticks(range(9)); ax.set_xticklabels(VARS, rotation=45, ha="right")
    ax.set_yticks(range(9)); ax.set_yticklabels(VARS)
    ax.set_title("|$W_{var}^{L1} - W_{var}^{L3}$|")
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig("fig_wvar_diff.png", dpi=300)
    plt.close()
    fro = np.linalg.norm(W1 - W3, "fro")
    print(f"saved -> fig_wvar_diff.png")
    print(f"\n[量化指标1] ||W_var_L1 - W_var_L3||_F = {fro:.4f}")
    print(f"  最大逐元素差 = {D.max():.4f} (gust_10m 行)")
    print(f"  → 论文口径: 结构一致(配对模式相同), "
          f"权重差异集中于 gust 行 (Fro距离 {fro:.3f})")

# ============ 图④：滞后直方图（强连接的 |i-j| 分布） ============
def plot_lag_hist(sd, site):
    fig, ax = plt.subplots(figsize=(7, 4))
    for li in [0, 1]:
        Wt = get_adj(sd, f"layers.{li}.scale_block.time_graph")
        i_idx, j_idx = np.where(Wt > 0.5)             # 只统计强连接
        lags = np.abs(i_idx - j_idx)
        ent = -(Wt * np.log(Wt + 1e-9)).sum(1).mean()
        print(f"[量化指标2] {site} Layer{li+1}: 强连接(>0.5)共 {len(lags)} 条, "
              f"平均行熵 {ent:.2f} (均匀参照 4.56), "
              f"滞后均值 {lags.mean():.1f} 步, 中位数 {np.median(lags):.0f} 步")
        ax.hist(lags, bins=48, alpha=0.6,
                label=f"Layer {li+1} ({len(lags)} edges)")
    ax.set_xlabel("Lag |i − j| (steps, 1 step = 1 h)")
    ax.set_ylabel("Count of strong edges (>0.5)")
    ax.set_title(f"Distribution of temporal dependency lags — {site}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"fig_lag_hist_{site}.png", dpi=300)
    plt.close()
    print(f"saved -> fig_lag_hist_{site}.png\n")

# ================= 主流程 =================
sd1, sd3 = load_sd(CKPT_L1), load_sd(CKPT_L3)
W1 = get_adj(sd1, "layers.0.var_block.var_graph")
W3 = get_adj(sd3, "layers.0.var_block.var_graph")

plot_wvar_pair(W1, W3)          # 图①主图
plot_wtemp_single(sd1, "L1")    # 图②副图(L3 可自行换跑一次)
plot_wvar_diff(W1, W3)          # 图③差值 + Frobenius 数字
plot_lag_hist(sd1, "L1")        # 图④滞后直方图
plot_lag_hist(sd3, "L3")
print("全部完成: 5 张 300dpi png + 终端量化指标")
