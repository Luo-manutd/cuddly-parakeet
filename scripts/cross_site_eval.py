# -*- coding: utf-8 -*-
# cross_site_eval.py — 4×4 零样本跨站迁移矩阵
# 口径：源站 A 的模型 → 测试站 B 的 test split
#       （Scaler 用 B 站 train split 拟合，data_provider 内部完成）
# 对角线 = 原位基线，应与 repro 结果一致（sanity check）
# 运行位置：code/ 根目录
import argparse, os
import numpy as np
import pandas as pd
import torch
from data_provider.data_factory import data_provider
from models.CoGNN import Model

STATIONS = {'L1': 'Location1_hd.csv', 'L2': 'Location2_hd.csv',
            'L3': 'Location3_hd.csv', 'L4': 'Location4_hd.csv'}
#SEEDS=[2024]
SEEDS = [2024, 2025, 2026]     # 3 种子取平均；嫌慢先只留 [2024] 探路
OUT_CSV = 'cross_site_matrix.csv'

def base_args(data_path):
    return argparse.Namespace(
        model='CoGNN', data='custom', root_path='./dataset/', data_path=data_path,
        features='MS', target='Power', freq='h', seq_len=96, label_len=48,
        pred_len=48, enc_in=9, dec_in=9, c_out=1, d_model=256, n_heads=8,
        e_layers=2, d_layers=1, d_ff=512, moving_avg=25, factor=1,
        distil=True, dropout=0.1, embed='timeF', activation='gelu',
        output_attention=False, use_freqgate=False, use_gpu=False, gpu=0,
        use_multi_gpu=False, devices='0,1,2,3', num_workers=0, use_amp=False,
        do_predict=False, train_only=False, use_simam=True, use_scale=True,
        use_var=True, task_name='long_term_forecast', embed_type=0,
        individual=False, batch_size=32)

def find_ckpt(station, seed):   # 只用 repro 变体
    folder = (f"Wind_{station}_repro_s{seed}_CoGNN_custom_ftMS_"
              f"sl96_ll48_pl48_dm256_nh8_el2_dl1_df512_fc1_ebtimeF_dtTrue_test_0")
    d = os.path.join('./checkpoints', folder)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"未找到: {d}")
    pths = [f for f in os.listdir(d) if f.endswith('.pth')]
    if not pths:
        raise FileNotFoundError(f"{d} 内无 .pth 文件")
    return os.path.join(d, pths[0])

def main():
    device = torch.device('cpu')
    rows = []
    for seed in SEEDS:
        for tgt, tgt_csv in STATIONS.items():
            # 测试站 B 的数据只收集一次（Scaler 用 B 站 train split 拟合）
            ds, dl = data_provider(base_args(tgt_csv), 'test')
            X, XM, Y, YM = [], [], [], []
            for bx, bxm, by, bym in dl:
                X.append(bx); XM.append(bxm); Y.append(by); YM.append(bym)
            X = torch.cat(X).float(); XM = torch.cat(XM).float()
            Y = torch.cat(Y).float(); YM = torch.cat(YM).float()
            print(f"\n[s{seed} → 测试站 {tgt}] test_X {tuple(X.shape)}")
            for src in STATIONS:   # 源站 A 的模型
                args = base_args(tgt_csv)   # 架构同构，csv 只影响数据侧
                model = Model(args).float().to(device)
                ckpt_path = find_ckpt(src, seed)
                try:
                    state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
                except Exception:
                    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
                if isinstance(state, dict) and 'model' in state and 'epoch' in state:
                    state = state['model']
                model.load_state_dict(state)
                model.eval()
                with torch.no_grad():
                    preds, trues = [], []
                    n = X.shape[0]; bs = 256
                    for i in range(0, n, bs):
                        bx, bxm = X[i:i+bs], XM[i:i+bs]
                        by, bym = Y[i:i+bs], YM[i:i+bs]
                        dec_inp = torch.cat(
                            [by[:, :args.label_len, :],
                             torch.zeros(by.shape[0], args.pred_len, by.shape[2])],
                            dim=1)
                        out = model(bx, bxm, dec_inp, bym)
                        out = out[:, -args.pred_len:, -1]     # MS: 目标列
                        tru = by[:, -args.pred_len:, -1]
                        preds.append(out); trues.append(tru)
                p = torch.cat(preds).numpy(); t = torch.cat(trues).numpy()
                rmse = float(np.sqrt(((p - t) ** 2).mean()))
                mae = float(np.abs(p - t).mean())
                rows.append({'seed': seed, 'src': src, 'tgt': tgt,
                             'rmse': rmse, 'mae': mae})
                tag = ' (diag)' if src == tgt else ''
                print(f"  源{src} → 测{tgt}{tag}  RMSE={rmse:.4f}  MAE={mae:.4f}")
                del model
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    # 汇总：对种子取平均，打印 4×4 矩阵
    df = pd.DataFrame(rows).groupby(['src', 'tgt'])[['rmse', 'mae']].mean().reset_index()
    print("\n===== RMSE 迁移矩阵（行=训练站, 列=测试站, 3 seed 平均）=====")
    print(df.pivot(index='src', columns='tgt', values='rmse').round(4))
    print("\n===== MAE 迁移矩阵 =====")
    print(df.pivot(index='src', columns='tgt', values='mae').round(4))
    print(f"\n完成，明细已存 {OUT_CSV}（共 {len(rows)} 行）")

if __name__ == '__main__':
    main()
