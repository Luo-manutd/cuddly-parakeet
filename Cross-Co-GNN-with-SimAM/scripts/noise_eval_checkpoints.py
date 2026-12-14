# -*- coding: utf-8 -*-
# noise_eval_checkpoints.py — 加载真实 checkpoint 的噪声鲁棒性评测
# 运行位置：code/ 根目录
import argparse, os
import numpy as np
import pandas as pd
import torch
from data_provider.data_factory import data_provider
from models.CoGNN import Model
# 临时改这三处，跑通再改回：
#STATIONS = {'L1': 'Location1_hd.csv'}          # 只测一站
#SEEDS = [2024]                                  # 只一种子
#SNR_LIST = [0, 50, 100]                         # 三档

STATIONS = {'L1': 'Location1_hd.csv', 'L2': 'Location2_hd.csv',
            'L3': 'Location3_hd.csv', 'L4': 'Location4_hd.csv'}
VARIANTS = {'repro': False, 'fga': True}      # use_freqgate
SEEDS = [2024, 2025, 2026]
SNR_LIST = [0, 10, 20, 30, 40, 50, 60, 70, 80, 100]
NOISE_SEED = 20260927                          # 固定：所有模型吃同一份噪声
OUT_CSV = 'noise_fga_vs_repro.csv'

def base_args(data_path, use_freqgate):
    return argparse.Namespace(
        model='CoGNN', data='custom', root_path='./dataset/', data_path=data_path,
        features='MS', target='Power', freq='h',
        seq_len=96, label_len=48, pred_len=48,
        enc_in=9, dec_in=9, c_out=1, d_model=256, n_heads=8,
        e_layers=2, d_layers=1, d_ff=512, moving_avg=25, factor=1,
        distil=True, dropout=0.1, embed='timeF', activation='gelu',
        output_attention=False, use_freqgate=use_freqgate,
        use_gpu=False, gpu=0, use_multi_gpu=False, devices='0,1,2,3',
        num_workers=0, use_amp=False, do_predict=False, train_only=False,
        use_simam=True, use_scale=True, use_var=True,
        task_name='long_term_forecast',
        embed_type=0, individual=False,batch_size=32)

def find_ckpt(station, variant, seed):
    folder = (f"Wind_{station}_{variant}_s{seed}_CoGNN_custom_ftMS_"
              f"sl96_ll48_pl48_dm256_nh8_el2_dl1_df512_fc1_ebtimeF_dtTrue_test_0")
    d = os.path.join('./checkpoints', folder)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"未找到: {d}")
    pths = [f for f in os.listdir(d) if f.endswith('.pth')]
    if not pths:
        raise FileNotFoundError(f"{d} 内无 .pth 文件")
    return os.path.join(d, pths[0])

def add_noise(x, snr_db, gen):
    if snr_db >= 100:
        return x
    sp = x.pow(2).mean()
    noise_power = sp / (10 ** (snr_db / 10))
    return x + torch.randn(x.shape, generator=gen) * torch.sqrt(noise_power)

def main():
    device = torch.device('cpu')
    rows = []
    for station, csv_name in STATIONS.items():
        # 测试集只收集一次（同站所有模型共用）
        ds, dl = data_provider(base_args(csv_name, False), 'test')
        X, XM, Y, YM = [], [], [], []
        for bx, bxm, by, bym in dl:
            X.append(bx); XM.append(bxm); Y.append(by); YM.append(bym)
        X = torch.cat(X).float(); 
        XM = torch.cat(XM).float()
        Y = torch.cat(Y).float(); 
        YM = torch.cat(YM).float()
        print(f"\n[{station}] test_X {tuple(X.shape)}  SNR档数 {len(SNR_LIST)}")

        for variant, fga_flag in VARIANTS.items():
            for seed in SEEDS:
                args = base_args(csv_name, fga_flag)
                model = Model(args).float().to(device)
                ckpt_path = find_ckpt(station, variant, seed)
                try:
                    state = torch.load(ckpt_path, map_location='cpu',
                           weights_only=True)
                except Exception:
                    state = torch.load(ckpt_path, map_location='cpu',
                           weights_only=False)
                if isinstance(state, dict) and 'model' in state and 'epoch' in state:
                    state = state['model']
                model.load_state_dict(state)
                model.eval()

                for snr in SNR_LIST:
                    gen = torch.Generator().manual_seed(NOISE_SEED + snr)
                    Xn = add_noise(X, snr, gen)
                    with torch.no_grad():
                        preds, trues = [], []
                        n = X.shape[0]; bs = 256
                        for i in range(0, n, bs):
                            bx, bxm = Xn[i:i+bs], XM[i:i+bs]
                            by, bym = Y[i:i+bs], YM[i:i+bs]
                            dec_inp = torch.cat(
                                [by[:, :args.label_len, :],
                                 torch.zeros(by.shape[0], args.pred_len, by.shape[2])], dim=1)
                            out = model(bx, bxm, dec_inp, bym)
                            out = out[:, -args.pred_len:, -1]   # MS: 取目标列
                            tru = by[:, -args.pred_len:, -1]
                            preds.append(out); trues.append(tru)
                        p = torch.cat(preds).numpy(); t = torch.cat(trues).numpy()
                        mse = ((p - t) ** 2).mean()
                        rmse = float(np.sqrt(mse))
                        mae = float(np.abs(p - t).mean())
                    rows.append({'station': station, 'variant': variant,
                                 'seed': seed, 'snr_db': snr,
                                 'rmse': rmse, 'mae': mae})
                    print(f"  {station}/{variant}/s{seed} SNR={snr:>3}dB  RMSE={rmse:.4f} MAE={mae:.4f}")
                del model

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"\n完成，结果已存 {OUT_CSV}（共 {len(rows)} 行）")

if __name__ == '__main__':
    main()
