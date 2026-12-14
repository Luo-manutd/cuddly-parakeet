import numpy as np, os, glob, sys

def cqr_calibrate(res_dir, alpha=0.2, per_step=False):
    q_val = np.load(os.path.join(res_dir, 'val_pred_quantile.npy'))  # (nv, 48, 5)
    y_val = np.load(os.path.join(res_dir, 'val_true.npy'))           # (nv, 48, 1)
    q_test = np.load(os.path.join(res_dir, 'pred_quantile.npy'))     # (nt, 48, 5)
    y_test = np.load(os.path.join(res_dir, 'true.npy')) \
             if os.path.exists(os.path.join(res_dir, 'true.npy')) else None
    # ↑ 如果你 test 循环里也存了 true.npy 就直接用；
    #   没存的话把 y_test 那行改成重新拼一份（照抄 test 循环的取真值部分）

    lo, hi = 0, 4              # Q10 / Q90 在最后一维的索引
    yv = y_val[..., 0]         # (nv, 48)

    # ① conformity 分数（验证集）
    E = np.maximum(q_val[..., lo] - yv, yv - q_val[..., hi])   # (nv, 48)
    n = E.shape[0]
    q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)

    if per_step:   # 方案 B：48 个 horizon 步各算各的 Q̂（更细，推荐试一下）
        Qhat = np.quantile(E, q_level, axis=0, method='higher')     # (48,)
        Qhat = Qhat[None, :]                                  # (1,48,1)
    else:          # 方案 A：全局一个 Q̂（更稳，方差小）
        Qhat = np.quantile(E, q_level, method='higher')             # 标量

    # ② test 区间外扩
    q_new = q_test.copy()
    q_new[..., lo] = q_test[..., lo] - Qhat
    q_new[..., hi] = q_test[..., hi] + Qhat

    # ③ 校准后指标
    if y_test is not None:
        yt = y_test[..., 0]
        cov  = ((yt >= q_new[..., lo]) & (yt <= q_new[..., hi])).mean()
        miw  = (q_new[..., hi] - q_new[..., lo]).mean()
        print(f"{os.path.basename(res_dir)[:40]}  "
              f"Qhat={np.mean(Qhat):.4f}  CR80: {cov:.4f}  MIW80: {miw:.4f}")
    np.save(os.path.join(res_dir, 'pred_quantile_calibrated.npy'), q_new)
    return Qhat

if __name__ == '__main__':
    for d in sorted(glob.glob(r'.\results\Wind_L4_joint_s202*_qv3_*')):
        cqr_calibrate(d, per_step=(sys.argv[1] == 'step') if len(sys.argv) > 1 else False)
