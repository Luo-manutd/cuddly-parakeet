# joint_eval.py — 评测 joint 模型的三任务 RMSE/MAE
import os, glob, argparse
import numpy as np, pandas as pd, torch
from data_provider.data_factory import data_provider
from models.CoGNN import Model

def base_args(csv):
    return argparse.Namespace(
        model='CoGNN', data='custom', root_path='./dataset/', data_path=csv,
        features='MS', target='Power', freq='h', seq_len=96, label_len=48,
        pred_len=48, enc_in=9, dec_in=9, c_out=1, d_model=256, n_heads=8,
        e_layers=2, d_layers=1, d_ff=512, moving_avg=25, factor=1, distil=True,
        dropout=0.1, embed='timeF', activation='gelu', output_attention=False,
        use_freqgate=False, use_gpu=False, gpu=0, use_multi_gpu=False,
        devices='0', num_workers=0, use_amp=False, do_predict=False,
        train_only=False, use_simam=True, use_scale=True, use_var=True,
        task_name='long_term_forecast', embed_type=0, individual=False,
        batch_size=32, joint_mode=True, wind_channel=3, gust_channel=7,
        quantile_mode=False)

def find_ckpt(setting):
    d = os.path.join('./checkpoints', setting)
    pths = [f for f in os.listdir(d) if f.endswith('.pth')]
    return os.path.join(d, pths[0])

def eval_one(setting, csv):
    args = base_args(csv)
    model = Model(args).float()
    state = torch.load(find_ckpt(setting), map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'model' in state and 'epoch' in state:
        state = state['model']
    model.load_state_dict(state)
    model.eval()

    _, dl = data_provider(args, 'test')
    P = {'power': [], 'wind': [], 'gust': []}
    T = {'power': [], 'wind': [], 'gust': []}
    with torch.no_grad():
        for bx, by, bxm, bym in dl:
            out = model(bx)
            power, wind, gust = out[0], out[1], out[2]
            P['power'].append(power); P['wind'].append(wind); P['gust'].append(gust)
            T['power'].append(by[:, -args.pred_len:, -1:])
            T['wind'].append(by[:, -args.pred_len:, args.wind_channel:args.wind_channel+1])
            T['gust'].append(by[:, -args.pred_len:, args.gust_channel:args.gust_channel+1])
    rows = []
    for k in ['power', 'wind', 'gust']:
        p = torch.cat(P[k]).numpy(); t = torch.cat(T[k]).numpy()
        rmse = float(np.sqrt(((p-t)**2).mean()))
        mae = float(np.abs(p-t).mean())
        rows.append(dict(setting=setting, task=k, rmse=rmse, mae=mae))
        print(f"{setting}  {k}: RMSE={rmse:.4f}  MAE={mae:.4f}")
    return rows

if __name__ == '__main__':
    STATIONS = {'L1': 'Location1_hd.csv', 'L2': 'Location2_hd.csv',
                'L3': 'Location3_hd.csv', 'L4': 'Location4_hd.csv'}
    all_rows = []
    for st, csv in STATIONS.items():
        for seed in [2024, 2025, 2026]:
            setting = (f"Wind_{st}_joint_s{seed}_CoGNN_custom_ftMS_"
                       f"sl96_ll48_pl48_dm256_nh8_el2_dl1_df512_fc1_ebtimeF_dtTrue_joint_{st}_0")
            if not os.path.isdir(os.path.join('./checkpoints', setting)):
                continue
            all_rows += eval_one(setting, csv)
    pd.DataFrame(all_rows).to_csv('joint_eval.csv', index=False)