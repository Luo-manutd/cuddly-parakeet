# calib_eval.py v2 —— 修复 true 的 (N,48,1) 形状问题
import numpy as np, glob, os

QL, QU = 0, 4   # 假设通道顺序 [q10,q25,q50,q75,q90]

for d in sorted(glob.glob('./results/Wind_L4_joint_s202*_qv3_*')):
    vq  = np.load(os.path.join(d,'val_pred_quantile.npy'))
    vt  = np.load(os.path.join(d,'val_true.npy')).squeeze(-1)   # ← 关键修复
    pq  = np.load(os.path.join(d,'pred_quantile.npy'))
    pqc = np.load(os.path.join(d,'pred_quantile_calibrated.npy'))
    yt  = np.load(os.path.join(d,'true.npy')).squeeze(-1)       # ← 关键修复

    def cr_miw(low, up, y):
        cov = ((y >= low) & (y <= up)).mean()
        return cov, (up - low).mean()

    # --- 校准前（test）---
    cr0, miw0 = cr_miw(pq[...,QL], pq[...,QU], yt)

    # --- 用 val 算 conformal 修正项（对照口径）---
    s = np.maximum(vq[...,QL] - vt, vt - vq[...,QU])
    n = s.shape[0]
    qhat = np.quantile(s, min(1.0, np.ceil((n+1)*0.8)/n), method='higher')

    # --- 校准后（盘上产物）---
    cr1, miw1 = cr_miw(pqc[...,QL], pqc[...,QU], yt)
    # --- 校准后（自算复核）---
    cr2, miw2 = cr_miw(pq[...,QL]-qhat, pq[...,QU]+qhat, yt)

    tag = os.path.basename(d)[:28]
    print(f"{tag}")
    print(f"  raw        CR80={cr0:.4f}  MIW80={miw0:.4f}")
    print(f"  calibrated CR80={cr1:.4f}  MIW80={miw1:.4f}   qhat={qhat:.4f}")
    print(f"  recompute  CR80={cr2:.4f}  MIW80={miw2:.4f}")
