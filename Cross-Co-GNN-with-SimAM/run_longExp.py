import argparse
import os  
from exp.exp_main import Exp_Main
import random
import numpy as np
import torch


# Fix random seed for reproducibility
def fix_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='CoGNN for Time Series Forecasting')

    # =========================
    # 基础配置 (Basic Config)
    # =========================
    parser.add_argument('--seed', type=int, default=2024, help='random seed')
    parser.add_argument('--is_training', type=int, default=1, help='status')
    parser.add_argument('--train_only', type=bool, default=False,
                        help='perform training on full input dataset without validation and testing')
    # Set default model_id to Wind_CoGNN
    parser.add_argument('--model_id', type=str, default='Wind_CoGNN', help='model id')
    # Set default model to CoGNN
    parser.add_argument('--model', type=str, default='CoGNN', help='model name')

    # =========================
    # Data Loading (Data Loader)
    # =========================
    parser.add_argument('--data', type=str, default='custom', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./dataset/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='Location1_hd.csv', help='data file')
    parser.add_argument('--features', type=str, default='MS',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='Power', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # =========================
    # Forecasting Task
    # =========================
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=48, help='prediction sequence length')

    # =========================
    # Model Parameters
    # =========================
    parser.add_argument('--enc_in', type=int, default=9, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=9, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=1, help='output size')

    parser.add_argument('--d_model', type=int, default=256, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=512, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')
    parser.add_argument('--use_freqgate', action='store_true', default=False,
                    help='enable FreqGateAttention to replace SimAM')

    # =========================
    # Optimization and Training
    # =========================
    parser.add_argument('--num_workers', type=int, default=0, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=5, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0005, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='mse', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # =========================
    # GPU Configuration
    # =========================
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')
    parser.add_argument('--test_flop', action='store_true', default=False, help='See utils/tools for usage')
    parser.add_argument('--joint_mode', action='store_true', default=False,
                    help='enable multi-task joint learning (power+wind+gust+quantile)')
    parser.add_argument('--wind_channel', type=int, default=3)
    parser.add_argument('--gust_channel', type=int, default=7)
    parser.add_argument('--lam_w', type=float, default=0.5)
    parser.add_argument('--lam_g', type=float, default=0.5)
    parser.add_argument('--lam_q', type=float, default=1.0)
    parser.add_argument('--lam_s', type=float, default=1e-4)
    parser.add_argument('--dynamic_scale', action='store_true', default=False)
    parser.add_argument('--finetune_mode', action='store_true', default=False)
    parser.add_argument('--finetune_epochs', type=int, default=5)
    parser.add_argument('--load_ckpt', type=str, default='', help='path to source checkpoint for finetuning')
    parser.add_argument('--defect_type', type=str, default='none',
                    choices=['none', 'missing', 'outlier', 'dropout'])
    parser.add_argument('--defect_ratio', type=float, default=0.0)

    args = parser.parse_args()
    fix_seed(args.seed)
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print(args)

    Exp = Exp_Main

    def get_setting_str(args, ii):
        joint_tag = '_joint' if getattr(args, 'joint_mode', False) else ''
        return '{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.factor,
            args.embed,
            args.distil,
            args.des, 
            joint_tag,
            ii
        )

    if args.is_training:
        for ii in range(args.itr):
            setting = get_setting_str(args, ii)

            exp = Exp(args)  # set experiments
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            if not args.train_only:
                print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.test(setting)

            if args.do_predict:
                print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.predict(setting, True)

            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = get_setting_str(args, ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)

        if args.do_predict:
            print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.predict(setting, True)
            
        torch.cuda.empty_cache()
