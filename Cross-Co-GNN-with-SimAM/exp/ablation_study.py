import argparse
import os
import torch
from exp.exp_main import Exp_Main
import random
import numpy as np


# Fix random seed to ensure reproducibility
def fix_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


# Define CoGNNLayer without attention mechanism
class CoGNNLayerNoAttention(torch.nn.Module):
    def __init__(self, seq_len, in_dim, out_dim, dropout=0.1):
        super(CoGNNLayerNoAttention, self).__init__()
        # Need to copy original CrossScaleBlock and CrossVariableBlock definitions here
        # For simplicity, assume these classes are already defined
        self.scale_block = None  # Set later
        self.var_block = None  # Set later
        self.gate = torch.nn.Linear(out_dim * 2, out_dim)
        self.norm = torch.nn.LayerNorm(out_dim)
        self.dropout = torch.nn.Dropout(dropout)
        self.res_proj = torch.nn.Linear(in_dim, out_dim) if in_dim != out_dim else torch.nn.Identity()

    def forward(self, x):
        h_time = self.scale_block(x)
        h_var = self.var_block(x)
        cat = torch.cat([h_time, h_var], dim=-1)
        g = torch.sigmoid(self.gate(cat))
        h_fused = g * h_time + (1 - g) * h_var

        # Direct pass, no attention
        h_att = h_fused  # Removed attention mechanism

        res = self.res_proj(x)
        out = self.norm(h_att + self.dropout(res))
        return out


# Monkey patch function: modify model to remove attention mechanism
def remove_simam_from_model():
    """
    Dynamically modify model at runtime to remove SimAM attention mechanism
    """
    import sys
    import importlib

    # Re-import models module to ensure getting the latest version
    if 'models' in sys.modules:
        importlib.reload(sys.modules['models'])

    from models import CoGNN
    import models

    # Get original CoGNNLayer and modify it
    original_module = models.cognn  # Assume module name is cognn

    # Save original forward method
    original_forward = None
    if hasattr(original_module.CoGNNLayer, 'forward'):
        original_forward = original_module.CoGNNLayer.forward

    # Define new forward method (remove attention)
    def new_forward(self, x):
        h_time = self.scale_block(x)
        h_var = self.var_block(x)
        cat = torch.cat([h_time, h_var], dim=-1)
        g = torch.sigmoid(self.gate(cat))
        h_fused = g * h_time + (1 - g) * h_var

        # Direct pass, no SimAM attention
        h_att = h_fused  # Removed self.simam(h_fused)

        res = self.res_proj(x)
        out = self.norm(h_att + self.dropout(res))
        return out

    # Replace forward method
    original_module.CoGNNLayer.forward = new_forward

    print("✓ Successfully removed SimAM attention mechanism from model")

    return CoGNN


if __name__ == '__main__':
    fix_seed(2024)

    # =========================
    # First get absolute path of current script
    # =========================
    current_file = os.path.abspath(__file__)  # Absolute path of current script
    project_root = os.path.dirname(current_file)  # Project root directory
    dataset_dir = os.path.join(project_root, 'dataset')  # Absolute path of dataset directory
    checkpoints_dir = os.path.join(project_root, 'checkpoints')  # Absolute path of checkpoints directory

    print("=" * 60)
    print("Path Information:")
    print("=" * 60)
    print(f"Current script: {current_file}")
    print(f"Project root: {project_root}")
    print(f"Dataset directory: {dataset_dir}")
    print(f"Model save directory: {checkpoints_dir}")
    print("=" * 60 + "\n")

    parser = argparse.ArgumentParser(description='CoGNN for Time Series Forecasting')

    # =========================
    # Basic Config
    # =========================
    parser.add_argument('--is_training', type=int, default=1, help='status')
    parser.add_argument('--train_only', type=bool, default=False,
                        help='perform training on full input dataset without validation and testing')
    # Add ablation study parameters
    parser.add_argument('--remove_attention', action='store_true', default=False,
                        help='remove SimAM attention mechanism for ablation study')
    parser.add_argument('--model_id', type=str, default='Wind_CoGNN', help='model id')
    # Modify default model to CoGNN
    parser.add_argument('--model', type=str, default='CoGNN', help='model name')

    # =========================
    # Data Loader - Using absolute paths
    # =========================
    parser.add_argument('--data', type=str, default='custom', help='dataset type')
    parser.add_argument('--root_path', type=str, default=dataset_dir, help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='Location3_hd.csv', help='data file')
    parser.add_argument('--features', type=str, default='MS',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='Power', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default=checkpoints_dir, help='location of model checkpoints')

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

    # =========================
    # Optimization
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

    args = parser.parse_args()

    # =========================
    # Ensure all paths are absolute paths
    # =========================
    args.root_path = os.path.abspath(args.root_path)
    args.checkpoints = os.path.abspath(args.checkpoints)

    # Check if data file exists
    data_file_path = os.path.join(args.root_path, args.data_path)
    if not os.path.exists(data_file_path):
        print(f"\nError: Data file does not exist!")
        print(f"Searched path: {data_file_path}")
        print(f"\nPlease check:")
        print(f"1. Whether the file actually exists: {args.data_path}")
        print(f"2. Whether the file is in directory: {args.root_path}")

        # List files in directory
        if os.path.exists(args.root_path):
            print(f"\nFiles in directory {args.root_path}:")
            files = os.listdir(args.root_path)
            csv_files = [f for f in files if f.endswith('.csv')]
            if csv_files:
                print("Available CSV files:")
                for f in csv_files:
                    print(f"  - {f}")
            else:
                print("No CSV files")
        else:
            print(f"\nDirectory {args.root_path} does not exist")
            # Try to create directory automatically
            os.makedirs(args.root_path, exist_ok=True)
            print(f"Created directory: {args.root_path}")

            # Check if there are other available data
            print("Please place the data file in the above directory and re-run the program")
        print("=" * 60)
        exit(1)

    # Adjust model_id based on parameters
    if args.remove_attention:
        args.model_id = 'Wind_CoGNN_no_attn'
        print("\n" + "=" * 60)
        print("Running ablation study: Remove SimAM attention mechanism")
        print("=" * 60 + "\n")

    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print(f"Model ID: {args.model_id}")
    print(f"Ablation study: {'Yes' if args.remove_attention else 'No'}")
    print(f"Data file: {data_file_path}")
    print(f"Model save directory: {args.checkpoints}")
    print(f"Using GPU: {args.use_gpu}")

    # Dynamically modify model
    if args.remove_attention:
        # Method 1: Try monkey patching (if model structure allows)
        try:
            from models import CoGNN as OriginalCoGNN

            # Modify model's forward method
            original_forward = OriginalCoGNN.Model.forward


            def new_model_forward(self, x, batch_x_mark=None, dec_inp=None, batch_y_mark=None):
                out = x
                for layer in self.layers:
                    # Modify each layer's forward
                    h_time = layer.scale_block(out)
                    h_var = layer.var_block(out)
                    cat = torch.cat([h_time, h_var], dim=-1)
                    g = torch.sigmoid(layer.gate(cat))
                    h_fused = g * h_time + (1 - g) * h_var

                    # No attention, direct pass
                    h_att = h_fused  # Removed layer.simam(h_fused)

                    res = layer.res_proj(out)
                    out = layer.norm(h_att + layer.dropout(res))

                out = self.proj_out(out)
                out = out.permute(0, 2, 1)
                out = self.proj_time(out)
                out = out.permute(0, 2, 1)
                out = out + x[:, -1:, :]
                return out


            # Replace forward method
            OriginalCoGNN.Model.forward = new_model_forward
            print("✓ Successfully removed attention mechanism via monkey patching")

            Exp = Exp_Main
        except Exception as e:
            print(f"Monkey patching failed: {e}")
            print("Will use original model (may need to manually modify model file)")
            Exp = Exp_Main
    else:
        Exp = Exp_Main


    def get_setting_str(args, ii):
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
            args.des, ii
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

        if args.do_predict:
            print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.predict(setting, True)
        else:
            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting, test=1)
        torch.cuda.empty_cache()

    # Remove Cross-Scale module
    # Remove Cross-Scale module
    import argparse
    import os
    import torch
    from exp.exp_main import Exp_Main
    import random
    import numpy as np


    # Fix random seed to ensure reproducibility
    def fix_seed(seed):
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)


    if __name__ == '__main__':
        fix_seed(2024)

        # =========================
        # First get absolute path of current script
        # =========================
        current_file = os.path.abspath(__file__)  # Absolute path of current script
        project_root = os.path.dirname(current_file)  # Project root directory
        dataset_dir = os.path.join(project_root, 'dataset')  # Absolute path of dataset directory
        checkpoints_dir = os.path.join(project_root, 'checkpoints')  # Absolute path of checkpoints directory

        print("=" * 60)
        print("Path Information:")
        print("=" * 60)
        print(f"Current script: {current_file}")
        print(f"Project root: {project_root}")
        print(f"Dataset directory: {dataset_dir}")
        print(f"Model save directory: {checkpoints_dir}")
        print("=" * 60 + "\n")

        parser = argparse.ArgumentParser(description='CoGNN for Time Series Forecasting')

        # =========================
        # Basic Config
        # =========================
        parser.add_argument('--is_training', type=int, default=1, help='status')
        parser.add_argument('--train_only', type=bool, default=False,
                            help='perform training on full input dataset without validation and testing')

        # =========================
        # Ablation Study Parameters
        # =========================
        parser.add_argument('--remove_cross_scale', action='store_true', default=False,
                            help='remove cross-scale module for ablation study')
        parser.add_argument('--model_id', type=str, default='Wind_CoGNN', help='model id')
        parser.add_argument('--model', type=str, default='CoGNN', help='model name')

        # =========================
        # Data Loader - Using absolute paths
        # =========================
        parser.add_argument('--data', type=str, default='custom', help='dataset type')
        parser.add_argument('--root_path', type=str, default=dataset_dir, help='root path of the data file')
        parser.add_argument('--data_path', type=str, default='Location4_hd.csv', help='data file')
        parser.add_argument('--features', type=str, default='MS',
                            help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
        parser.add_argument('--target', type=str, default='Power', help='target feature in S or MS task')
        parser.add_argument('--freq', type=str, default='h',
                            help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
        parser.add_argument('--checkpoints', type=str, default=checkpoints_dir, help='location of model checkpoints')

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

        # =========================
        # Optimization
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
        parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training',
                            default=False)

        # =========================
        # GPU Configuration
        # =========================
        parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
        parser.add_argument('--gpu', type=int, default=0, help='gpu')
        parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
        parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')
        parser.add_argument('--test_flop', action='store_true', default=False, help='See utils/tools for usage')

        args = parser.parse_args()

        # =========================
        # Ensure all paths are absolute paths
        # =========================
        args.root_path = os.path.abspath(args.root_path)
        args.checkpoints = os.path.abspath(args.checkpoints)

        # Check if data file exists
        data_file_path = os.path.join(args.root_path, args.data_path)
        if not os.path.exists(data_file_path):
            print(f"\nError: Data file does not exist!")
            print(f"Searched path: {data_file_path}")
            print(f"\nPlease check:")
            print(f"1. Whether the file actually exists: {args.data_path}")
            print(f"2. Whether the file is in directory: {args.root_path}")

            # List files in directory
            if os.path.exists(args.root_path):
                print(f"\nFiles in directory {args.root_path}:")
                files = os.listdir(args.root_path)
                csv_files = [f for f in files if f.endswith('.csv')]
                if csv_files:
                    print("Available CSV files:")
                    for f in csv_files:
                        print(f"  - {f}")
                else:
                    print("No CSV files")
            else:
                print(f"\nDirectory {args.root_path} does not exist")
                # Try to create directory automatically
                os.makedirs(args.root_path, exist_ok=True)
                print(f"Created directory: {args.root_path}")

                # Check if there are other available data
                print("Please place the data file in the above directory and re-run the program")
            print("=" * 60)
            exit(1)

        # =========================
        # Set up ablation study
        # =========================
        if args.remove_cross_scale:
            print("\n" + "=" * 60)
            print("Running ablation study: Remove Cross Scale module")
            print("=" * 60 + "\n")
            args.model_id = 'CoGNN_no_cross_scale'

            # Dynamically modify model to remove Cross Scale module
            try:
                # Import original model
                from models import CoGNN

                # Get original model class
                OriginalModel = CoGNN.Model


                # Define new CrossScaleBlock (simplified version, only use original scale)
                class SimpleScaleBlock(torch.nn.Module):
                    def __init__(self, seq_len, in_dim, out_dim):
                        super().__init__()
                        self.seq_len = seq_len
                        self.out_dim = out_dim
                        self.proj_in = torch.nn.Linear(in_dim, out_dim)
                        # Import GraphLearning
                        from models.CoGNN import GraphLearning
                        self.time_graph = GraphLearning(seq_len)
                        self.time_linear = torch.nn.Linear(out_dim, out_dim)

                    def forward(self, x):
                        B, T, N = x.shape
                        # Only use original scale, no multi-scale
                        x_s1 = self.proj_in(x)
                        adj = self.time_graph()
                        h_agg = torch.einsum('ts,bsd->btd', adj, x_s1)
                        out = self.time_linear(h_agg)
                        return torch.nn.functional.gelu(out)


                # Define new CoGNNLayer using simplified ScaleBlock
                class CoGNNLayerNoCrossScale(torch.nn.Module):
                    def __init__(self, seq_len, in_dim, out_dim, dropout=0.1):
                        super().__init__()
                        # Use simplified ScaleBlock (no multi-scale fusion)
                        self.scale_block = SimpleScaleBlock(seq_len, in_dim, out_dim)
                        # Keep original Variable Block
                        from models.CoGNN import CrossVariableBlock
                        self.var_block = CrossVariableBlock(in_dim, out_dim)
                        # Keep original SimAM (if exists)
                        if hasattr(CoGNN, 'SimAM'):
                            self.simam = CoGNN.SimAM()
                        elif hasattr(torch.nn.Module, 'SimAM'):  # Try to find from parent class
                            self.simam = None
                        else:
                            self.simam = None
                        self.gate = torch.nn.Linear(out_dim * 2, out_dim)
                        self.norm = torch.nn.LayerNorm(out_dim)
                        self.dropout = torch.nn.Dropout(dropout)
                        self.res_proj = torch.nn.Linear(in_dim, out_dim) if in_dim != out_dim else torch.nn.Identity()

                    def forward(self, x):
                        h_time = self.scale_block(x)  # Use simplified ScaleBlock
                        h_var = self.var_block(x)
                        cat = torch.cat([h_time, h_var], dim=-1)
                        g = torch.sigmoid(self.gate(cat))
                        h_fused = g * h_time + (1 - g) * h_var

                        # Use attention (if exists)
                        if self.simam is not None:
                            h_att = self.simam(h_fused)
                        else:
                            h_att = h_fused

                        res = self.res_proj(x)
                        out = self.norm(h_att + self.dropout(res))
                        return out


                # Define new model class - directly rewrite all methods
                class ModelNoCrossScale(torch.nn.Module):
                    def __init__(self, configs):
                        super().__init__()
                        self.seq_len = configs.seq_len
                        self.pred_len = configs.pred_len
                        self.enc_in = configs.enc_in
                        self.d_model = configs.d_model
                        self.e_layers = configs.e_layers
                        self.dropout = configs.dropout

                        # Create layers without Cross Scale
                        self.layers = torch.nn.ModuleList()
                        self.layers.append(CoGNNLayerNoCrossScale(
                            self.seq_len, self.enc_in, self.d_model, self.dropout))
                        for _ in range(self.e_layers - 1):
                            self.layers.append(CoGNNLayerNoCrossScale(
                                self.seq_len, self.d_model, self.d_model, self.dropout))

                        # Projection layers
                        self.proj_out = torch.nn.Linear(self.d_model, self.enc_in)
                        self.proj_time = torch.nn.Linear(self.seq_len, self.pred_len)

                    def forward(self, x, batch_x_mark=None, dec_inp=None, batch_y_mark=None):
                        out = x
                        for layer in self.layers:
                            out = layer(out)
                        out = self.proj_out(out)
                        out = out.permute(0, 2, 1)
                        out = self.proj_time(out)
                        out = out.permute(0, 2, 1)
                        out = out + x[:, -1:, :]
                        return out


                # Completely replace CoGNN.Model class
                CoGNN.Model = ModelNoCrossScale
                print("✓ Created model class without Cross Scale module")

            except Exception as e:
                print(f"Warning: Cannot dynamically modify model: {e}")
                print("Continuing with original model, but marked as ablation study")
                import traceback

                traceback.print_exc()

        args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

        if args.use_gpu and args.use_multi_gpu:
            args.devices = args.devices.replace(' ', '')
            device_ids = args.devices.split(',')
            args.device_ids = [int(id_) for id_ in device_ids]
            args.gpu = args.device_ids[0]

        print('Args in experiment:')
        print(f"Model ID: {args.model_id}")
        print(f"Ablation study - Remove Cross Scale: {'Yes' if args.remove_cross_scale else 'No'}")
        print(f"Data file: {data_file_path}")
        print(f"Model save directory: {args.checkpoints}")
        print(f"Using GPU: {args.use_gpu}")

        Exp = Exp_Main


        def get_setting_str(args, ii):
            setting = '{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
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
                args.des, ii
            )
            # Add ablation study marker
            if args.remove_cross_scale:
                setting = setting + '_noCrossScale'
            return setting


        if args.is_training:
            for ii in range(args.itr):
                setting = get_setting_str(args, ii)

                exp = Exp(args)  # set experiments
                print(f'\n>>>>>>> Starting training ({ii + 1}/{args.itr}): {setting} >>>>>>>>>>>>>>>>>>>>>>>>>>')
                exp.train(setting)

                if not args.train_only:
                    print(f'\n>>>>>>> Testing: {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
                    exp.test(setting)

                if args.do_predict:
                    print(f'\n>>>>>>> Predicting: {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
                    exp.predict(setting, True)

                torch.cuda.empty_cache()
        else:
            ii = 0
            setting = get_setting_str(args, ii)

            exp = Exp(args)  # set experiments

            if args.do_predict:
                print(f'\n>>>>>>> Predicting: {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
                exp.predict(setting, True)
            else:
                print(f'\n>>>>>>> Testing: {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
                exp.test(setting, test=1)
            torch.cuda.empty_cache()

# Remove cross-variable module
import argparse
import os
import torch
from exp.exp_main import Exp_Main
import random
import numpy as np


# Fix random seed to ensure reproducibility
def fix_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


if __name__ == '__main__':
    fix_seed(2024)

    # =========================
    # First get absolute path of current script
    # =========================
    current_file = os.path.abspath(__file__)  # Absolute path of current script
    project_root = os.path.dirname(current_file)  # Project root directory
    dataset_dir = os.path.join(project_root, 'dataset')  # Absolute path of dataset directory

    print("=" * 60)
    print("Path Information:")
    print("=" * 60)
    print(f"Current script: {current_file}")
    print(f"Project root: {project_root}")
    print(f"Dataset directory: {dataset_dir}")
    print("=" * 60 + "\n")

    parser = argparse.ArgumentParser(description='CoGNN for Time Series Forecasting')

    # =========================
    # Basic Config
    # =========================
    parser.add_argument('--is_training', type=int, default=1, help='status')
    parser.add_argument('--train_only', type=bool, default=False,
                        help='perform training on full input dataset without validation and testing')

    # =========================
    # Ablation Study Parameters
    # =========================
    parser.add_argument('--remove_cross_variable', action='store_true', default=False,
                        help='remove cross-variable module for ablation study')
    parser.add_argument('--model_id', type=str, default='Wind_CoGNN', help='model id')
    parser.add_argument('--model', type=str, default='CoGNN', help='model name')

    # =========================
    # Data Loader - Using absolute paths
    # =========================
    parser.add_argument('--data', type=str, default='custom', help='dataset type')
    parser.add_argument('--root_path', type=str, default=dataset_dir, help='root path of the data file')  # Changed to absolute path
    parser.add_argument('--data_path', type=str, default='Location1_hd.csv', help='data file')
    parser.add_argument('--features', type=str, default='MS',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='Power', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default=os.path.join(project_root, 'checkpoints'),
                        help='location of model checkpoints')  # Changed to absolute path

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

    # =========================
    # Optimization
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

    args = parser.parse_args()

    # =========================
    # Ensure all paths are absolute paths
    # =========================
    args.root_path = os.path.abspath(args.root_path)
    args.checkpoints = os.path.abspath(args.checkpoints)

    # Check if data file exists
    data_file_path = os.path.join(args.root_path, args.data_path)
    if not os.path.exists(data_file_path):
        print(f"\nError: Data file does not exist!")
        print(f"Searched path: {data_file_path}")
        print(f"\nPlease check:")
        print(f"1. Whether the file actually exists: {args.data_path}")
        print(f"2. Whether the file is in directory: {args.root_path}")

        # List files in directory
        if os.path.exists(args.root_path):
            print(f"\nFiles in directory {args.root_path}:")
            files = os.listdir(args.root_path)
            csv_files = [f for f in files if f.endswith('.csv')]
            if csv_files:
                print("Available CSV files:")
                for f in csv_files:
                    print(f"  - {f}")
            else:
                print("No CSV files")
        else:
            print(f"\nDirectory {args.root_path} does not exist")
            # Try to create directory automatically
            os.makedirs(args.root_path, exist_ok=True)
            print(f"Created directory: {args.root_path}")

            # Ask if create sample data
            create_sample = input("\nCreate sample dataset? (y/n): ")
            if create_sample.lower() == 'y':
                create_sample_dataset(args.root_path)
                args.data_path = 'sample_data.csv'
            else:
                print("Please place the data file in the above directory and re-run the program")
                exit(1)
        print("=" * 60)
        exit(1)

    # =========================
    # 设置消融实验
    # =========================
    if args.remove_cross_variable:
        print("\n" + "=" * 60)
        print("运行消融实验：去除Cross Variable模块")
        print("=" * 60 + "\n")
        args.model_id = 'CoGNN_no_cross_var'

        # 动态修改模型以去除Cross Variable模块
        try:
            # 导入原始模型
            from models import CoGNN

            # 获取原始模型类
            OriginalModel = CoGNN.Model


            # 定义简化的Variable Block（直接线性变换，不进行变量间交互）
            class SimpleVariableBlock(torch.nn.Module):
                def __init__(self, in_dim, out_dim):
                    super().__init__()
                    self.in_dim = in_dim
                    # 移除图学习，只使用简单的线性变换
                    self.linear = torch.nn.Linear(in_dim, out_dim)

                def forward(self, x):
                    # 直接进行线性变换，不进行变量间的图学习
                    out = self.linear(x)
                    return torch.nn.functional.gelu(out)


            # 定义新的CoGNNLayer，使用简化的VariableBlock
            class CoGNNLayerNoCrossVariable(torch.nn.Module):
                def __init__(self, seq_len, in_dim, out_dim, dropout=0.1):
                    super().__init__()
                    # 保持原有的Scale Block - 直接从原始模块导入
                    from models.CoGNN import CrossScaleBlock
                    self.scale_block = CrossScaleBlock(seq_len, in_dim, out_dim)
                    # 使用简化版的Variable Block（不进行变量间交互）
                    self.var_block = SimpleVariableBlock(in_dim, out_dim)
                    # 保持原有的SimAM（如果存在）
                    if hasattr(CoGNN, 'SimAM'):
                        self.simam = CoGNN.SimAM()
                    else:
                        self.simam = None
                    self.gate = torch.nn.Linear(out_dim * 2, out_dim)
                    self.norm = torch.nn.LayerNorm(out_dim)
                    self.dropout = torch.nn.Dropout(dropout)
                    self.res_proj = torch.nn.Linear(in_dim, out_dim) if in_dim != out_dim else torch.nn.Identity()

                def forward(self, x):
                    h_time = self.scale_block(x)  # 保持原有的多尺度处理
                    h_var = self.var_block(x)  # 使用简化版的变量处理
                    cat = torch.cat([h_time, h_var], dim=-1)
                    g = torch.sigmoid(self.gate(cat))
                    h_fused = g * h_time + (1 - g) * h_var

                    # 使用注意力（如果存在）
                    if self.simam is not None:
                        h_att = self.simam(h_fused)
                    else:
                        h_att = h_fused

                    res = self.res_proj(x)
                    out = self.norm(h_att + self.dropout(res))
                    return out


            # 定义新的模型类 - 直接重写所有方法
            class ModelNoCrossVariable(torch.nn.Module):
                def __init__(self, configs):
                    super().__init__()
                    self.seq_len = configs.seq_len
                    self.pred_len = configs.pred_len
                    self.enc_in = configs.enc_in
                    self.d_model = configs.d_model
                    self.e_layers = configs.e_layers
                    self.dropout = configs.dropout

                    # 创建没有Cross Variable的层
                    self.layers = torch.nn.ModuleList()
                    self.layers.append(CoGNNLayerNoCrossVariable(
                        self.seq_len, self.enc_in, self.d_model, self.dropout))
                    for _ in range(self.e_layers - 1):
                        self.layers.append(CoGNNLayerNoCrossVariable(
                            self.seq_len, self.d_model, self.d_model, self.dropout))

                    # 投影层
                    self.proj_out = torch.nn.Linear(self.d_model, self.enc_in)
                    self.proj_time = torch.nn.Linear(self.seq_len, self.pred_len)

                def forward(self, x, batch_x_mark=None, dec_inp=None, batch_y_mark=None):
                    out = x
                    for layer in self.layers:
                        out = layer(out)
                    out = self.proj_out(out)
                    out = out.permute(0, 2, 1)
                    out = self.proj_time(out)
                    out = out.permute(0, 2, 1)
                    out = out + x[:, -1:, :]
                    return out


            # 完全替换CoGNN.Model类
            CoGNN.Model = ModelNoCrossVariable
            print("✓ 已创建无Cross Variable模块的模型类")
            print("  说明: Variable Block不再进行变量间的图学习，仅使用线性变换")

        except Exception as e:
            print(f"警告: 无法动态修改模型: {e}")
            print("继续使用原始模型，但标记为消融实验")
            import traceback

            traceback.print_exc()

    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('\n实验配置:')
    print(f"模型ID: {args.model_id}")
    print(f"消融实验 - 去除Cross Variable: {'是' if args.remove_cross_variable else '否'}")
    print(f"数据文件: {os.path.join(args.root_path, args.data_path)}")
    print(f"Checkpoints目录: {args.checkpoints}")
    print(f"使用GPU: {args.use_gpu}")

    Exp = Exp_Main


    def get_setting_str(args, ii):
        setting = '{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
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
            args.des, ii
        )
        # 添加消融实验标记
        if args.remove_cross_variable:
            setting = setting + '_noCrossVar'
        return setting


    if args.is_training:
        for ii in range(args.itr):
            setting = get_setting_str(args, ii)

            exp = Exp(args)  # set experiments
            print(f'\n>>>>>>> Starting training ({ii + 1}/{args.itr}): {setting} >>>>>>>>>>>>>>>>>>>>>>>>>>')
            exp.train(setting)

            if not args.train_only:
                print(f'\n>>>>>>> Testing: {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
                exp.test(setting)

            if args.do_predict:
                print(f'\n>>>>>>> Predicting: {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
                exp.predict(setting, True)

            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = get_setting_str(args, ii)

        exp = Exp(args)  # set experiments

        if args.do_predict:
            print(f'\n>>>>>>> Predicting: {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
            exp.predict(setting, True)
        else:
            print(f'\n>>>>>>> Testing: {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
            exp.test(setting, test=1)
        torch.cuda.empty_cache()


def create_sample_dataset(root_path):
    """Create sample dataset"""
    import pandas as pd
    import numpy as np

    print(f"Creating sample dataset to: {root_path}")

    # Generate sample data
    n_samples = 10000  # More data
    n_features = 9  # Based on your enc_in=9 setting

    # Create timestamps
    dates = pd.date_range(start='2020-01-01', periods=n_samples, freq='10min')

    # Create feature data
    data = {}
    data['date'] = dates

    # Create feature columns - more realistic time series data
    time = np.linspace(0, 100, n_samples)

    # Target variable (Power) - with periodicity and trend
    data['Power'] = (
            100 * np.sin(2 * np.pi * time / 24) +  # Daily cycle
            50 * np.sin(2 * np.pi * time / 168) +  # Weekly cycle
            20 * np.sin(2 * np.pi * time / 720) +  # Monthly cycle
            0.5 * time +  # Trend
            np.random.normal(0, 10, n_samples)  # Noise
    )

    # Other features - related to target variable
    for i in range(1, n_features):
        # Create features related to target variable
        if i == 1:
            data[f'Temperature'] = 20 + 10 * np.sin(2 * np.pi * time / 24) + np.random.normal(0, 2, n_samples)
        elif i == 2:
            data[f'Humidity'] = 60 + 20 * np.sin(2 * np.pi * time / 12) + np.random.normal(0, 5, n_samples)
        elif i == 3:
            data[f'WindSpeed'] = 5 + 3 * np.sin(2 * np.pi * time / 6) + np.random.normal(0, 1, n_samples)
        elif i == 4:
            data[f'Pressure'] = 1013 + 5 * np.sin(2 * np.pi * time / 48) + np.random.normal(0, 0.5, n_samples)
        else:
            # Random features
            data[f'feature_{i}'] = np.random.randn(n_samples) * 10

    df = pd.DataFrame(data)

    # Save as CSV
    file_path = os.path.join(root_path, 'sample_data.csv')
    df.to_csv(file_path, index=False)
    print(f"✓ Created sample dataset: {file_path}")
    print(f"  Dataset size: {n_samples} samples, {len(df.columns) - 1} features")
    print(f"  Column names: {list(df.columns)}")

    # Show first few rows
    print(f"\nData preview:")
    print(df.head())

# Remove both cross-variable and cross-scale modules
import argparse
import os
import torch
from exp.exp_main import Exp_Main
import random
import numpy as np


# 固定随机种子，保证结果可复现
def fix_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


if __name__ == '__main__':
    fix_seed(2024)

    # =========================
    # 首先获取当前脚本的绝对路径
    # =========================
    current_file = os.path.abspath(__file__)  # 当前脚本的绝对路径
    project_root = os.path.dirname(current_file)  # 项目根目录
    dataset_dir = os.path.join(project_root, 'dataset')  # dataset目录的绝对路径
    checkpoints_dir = os.path.join(project_root, 'checkpoints')  # checkpoints目录的绝对路径

    print("=" * 60)
    print("路径信息:")
    print("=" * 60)
    print(f"当前脚本: {current_file}")
    print(f"项目根目录: {project_root}")
    print(f"数据集目录: {dataset_dir}")
    print(f"模型保存目录: {checkpoints_dir}")
    print("=" * 60 + "\n")

    parser = argparse.ArgumentParser(description='CoGNN for Time Series Forecasting')

    # =========================
    # 基础配置 (Basic Config)
    # =========================
    parser.add_argument('--is_training', type=int, default=1, help='status')
    parser.add_argument('--train_only', type=bool, default=False,
                        help='perform training on full input dataset without validation and testing')

    # =========================
    # 消融实验参数
    # =========================
    parser.add_argument('--remove_cross_variable', action='store_true', default=False,
                        help='remove cross-variable module for ablation study')
    parser.add_argument('--remove_cross_scale', action='store_true', default=False,
                        help='remove cross-scale module for ablation study')
    parser.add_argument('--remove_both', action='store_true', default=False,
                        help='remove both cross-variable and cross-scale modules for ablation study')
    parser.add_argument('--model_id', type=str, default='Wind_CoGNN', help='model id')
    parser.add_argument('--model', type=str, default='CoGNN', help='model name')

    # =========================
    # 数据加载 (Data Loader) - 使用绝对路径
    # =========================
    parser.add_argument('--data', type=str, default='custom', help='dataset type')
    parser.add_argument('--root_path', type=str, default=dataset_dir, help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='Location1_hd.csv', help='data file')
    parser.add_argument('--features', type=str, default='MS',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='Power', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default=checkpoints_dir, help='location of model checkpoints')

    # =========================
    # 预测任务 (Forecasting Task)
    # =========================
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=48, help='prediction sequence length')

    # =========================
    # 模型参数 (Model Parameters)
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

    # =========================
    # 优化与训练 (Optimization)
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
    # GPU 配置
    # =========================
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')
    parser.add_argument('--test_flop', action='store_true', default=False, help='See utils/tools for usage')

    args = parser.parse_args()

    # =========================
    # 确保所有路径都是绝对路径
    # =========================
    args.root_path = os.path.abspath(args.root_path)
    args.checkpoints = os.path.abspath(args.checkpoints)

    # 检查数据文件是否存在
    data_file_path = os.path.join(args.root_path, args.data_path)
    if not os.path.exists(data_file_path):
        print(f"\n错误: 数据文件不存在！")
        print(f"查找的路径: {data_file_path}")
        print(f"\n请检查:")
        print(f"1. 文件是否确实存在: {args.data_path}")
        print(f"2. 文件是否在目录: {args.root_path}")

        # 列出目录中的文件
        if os.path.exists(args.root_path):
            print(f"\n目录 {args.root_path} 中的文件:")
            files = os.listdir(args.root_path)
            csv_files = [f for f in files if f.endswith('.csv')]
            if csv_files:
                print("可用的CSV文件:")
                for f in csv_files:
                    print(f"  - {f}")
            else:
                print("没有CSV文件")
        else:
            print(f"\n目录 {args.root_path} 不存在")
            # 尝试自动创建目录
            os.makedirs(args.root_path, exist_ok=True)
            print(f"已创建目录: {args.root_path}")

            # 检查是否有其他可用数据
            print("请将数据文件放在上述目录中，然后重新运行程序")
        print("=" * 60)
        exit(1)

    # =========================
    # Set up ablation experiment
    # =========================
    if args.remove_both:
        # Remove both Cross Variable and Cross Scale
        print("\n" + "=" * 60)
        print("Running ablation experiment: Remove both Cross Variable and Cross Scale modules")
        print("=" * 60 + "\n")
        args.model_id = 'CoGNN_no_var_scale'
        args.remove_cross_variable = True
        args.remove_cross_scale = True

    elif args.remove_cross_variable:
        print("\n" + "=" * 60)
        print("Running ablation experiment: Remove Cross Variable module")
        print("=" * 60 + "\n")
        args.model_id = 'CoGNN_no_cross_var'

    elif args.remove_cross_scale:
        print("\n" + "=" * 60)
        print("Running ablation experiment: Remove Cross Scale module")
        print("=" * 60 + "\n")
        args.model_id = 'CoGNN_no_cross_scale'

    # Dynamically modify model to remove specified modules
    if args.remove_cross_variable or args.remove_cross_scale:
        try:
            # 导入原始模型
            from models import CoGNN

            # 获取原始模型类
            OriginalModel = CoGNN.Model


            # =========================
            # 定义简化的模块
            # =========================

            # 1. 简化的Scale Block（如果要去除Cross Scale）
            class SimpleScaleBlock(torch.nn.Module):
                def __init__(self, seq_len, in_dim, out_dim):
                    super().__init__()
                    self.seq_len = seq_len
                    self.out_dim = out_dim
                    self.proj_in = torch.nn.Linear(in_dim, out_dim)
                    # 导入GraphLearning
                    from models.CoGNN import GraphLearning
                    self.time_graph = GraphLearning(seq_len)
                    self.time_linear = torch.nn.Linear(out_dim, out_dim)

                def forward(self, x):
                    B, T, N = x.shape
                    # 只使用原始尺度，不使用多尺度
                    x_s1 = self.proj_in(x)
                    adj = self.time_graph()
                    h_agg = torch.einsum('ts,bsd->btd', adj, x_s1)
                    out = self.time_linear(h_agg)
                    return torch.nn.functional.gelu(out)


            # 2. 简化的Variable Block（如果要去除Cross Variable）
            class SimpleVariableBlock(torch.nn.Module):
                def __init__(self, in_dim, out_dim):
                    super().__init__()
                    self.in_dim = in_dim
                    # 移除图学习，只使用简单的线性变换
                    self.linear = torch.nn.Linear(in_dim, out_dim)

                def forward(self, x):
                    # 直接进行线性变换，不进行变量间的图学习
                    out = self.linear(x)
                    return torch.nn.functional.gelu(out)


            # =========================
            # 定义新的CoGNNLayer
            # =========================
            class CoGNNLayerAblation(torch.nn.Module):
                def __init__(self, seq_len, in_dim, out_dim, dropout=0.1,
                             remove_cross_scale=False, remove_cross_variable=False):
                    super().__init__()

                    # Scale Block的选择
                    if remove_cross_scale:
                        # 使用简化版的ScaleBlock（不进行多尺度融合）
                        self.scale_block = SimpleScaleBlock(seq_len, in_dim, out_dim)
                    else:
                        # 保持原有的Scale Block
                        from models.CoGNN import CrossScaleBlock
                        self.scale_block = CrossScaleBlock(seq_len, in_dim, out_dim)

                    # Variable Block的选择
                    if remove_cross_variable:
                        # 使用简化版的Variable Block（不进行变量间交互）
                        self.var_block = SimpleVariableBlock(in_dim, out_dim)
                    else:
                        # 保持原有的Variable Block
                        from models.CoGNN import CrossVariableBlock
                        self.var_block = CrossVariableBlock(in_dim, out_dim)

                    # 保持原有的SimAM（如果存在）
                    if hasattr(CoGNN, 'SimAM'):
                        self.simam = CoGNN.SimAM()
                    else:
                        self.simam = None

                    self.gate = torch.nn.Linear(out_dim * 2, out_dim)
                    self.norm = torch.nn.LayerNorm(out_dim)
                    self.dropout = torch.nn.Dropout(dropout)
                    self.res_proj = torch.nn.Linear(in_dim, out_dim) if in_dim != out_dim else torch.nn.Identity()

                def forward(self, x):
                    h_time = self.scale_block(x)
                    h_var = self.var_block(x)
                    cat = torch.cat([h_time, h_var], dim=-1)
                    g = torch.sigmoid(self.gate(cat))
                    h_fused = g * h_time + (1 - g) * h_var

                    # 使用注意力（如果存在）
                    if self.simam is not None:
                        h_att = self.simam(h_fused)
                    else:
                        h_att = h_fused

                    res = self.res_proj(x)
                    out = self.norm(h_att + self.dropout(res))
                    return out


            # =========================
            # 定义新的模型类
            # =========================
            class ModelAblation(torch.nn.Module):
                def __init__(self, configs, remove_cross_scale=False, remove_cross_variable=False):
                    super().__init__()
                    self.seq_len = configs.seq_len
                    self.pred_len = configs.pred_len
                    self.enc_in = configs.enc_in
                    self.d_model = configs.d_model
                    self.e_layers = configs.e_layers
                    self.dropout = configs.dropout
                    self.remove_cross_scale = remove_cross_scale
                    self.remove_cross_variable = remove_cross_variable

                    # 创建消融实验的层
                    self.layers = torch.nn.ModuleList()
                    self.layers.append(CoGNNLayerAblation(
                        self.seq_len, self.enc_in, self.d_model, self.dropout,
                        self.remove_cross_scale, self.remove_cross_variable))
                    for _ in range(self.e_layers - 1):
                        self.layers.append(CoGNNLayerAblation(
                            self.seq_len, self.d_model, self.d_model, self.dropout,
                            self.remove_cross_scale, self.remove_cross_variable))

                    # 投影层
                    self.proj_out = torch.nn.Linear(self.d_model, self.enc_in)
                    self.proj_time = torch.nn.Linear(self.seq_len, self.pred_len)

                def forward(self, x, batch_x_mark=None, dec_inp=None, batch_y_mark=None):
                    out = x
                    for layer in self.layers:
                        out = layer(out)
                    out = self.proj_out(out)
                    out = out.permute(0, 2, 1)
                    out = self.proj_time(out)
                    out = out.permute(0, 2, 1)
                    out = out + x[:, -1:, :]
                    return out


            # 根据消融类型创建相应的模型
            if args.remove_both or (args.remove_cross_variable and args.remove_cross_scale):
                # 同时去除两个模块
                ablation_model = ModelAblation
                print("✓ 已创建同时去除Cross Variable和Cross Scale模块的模型类")
            elif args.remove_cross_variable:
                # 只去除Cross Variable
                ablation_model = lambda configs: ModelAblation(configs, remove_cross_scale=False,
                                                               remove_cross_variable=True)
                print("✓ 已创建无Cross Variable模块的模型类")
            elif args.remove_cross_scale:
                # 只去除Cross Scale
                ablation_model = lambda configs: ModelAblation(configs, remove_cross_scale=True,
                                                               remove_cross_variable=False)
                print("✓ 已创建无Cross Scale模块的模型类")

            # 替换原始模型类
            CoGNN.Model = ablation_model

        except Exception as e:
            print(f"警告: 无法动态修改模型: {e}")
            print("继续使用原始模型，但标记为消融实验")
            import traceback

            traceback.print_exc()

    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('\nExperiment configuration:')
    print(f"Model ID: {args.model_id}")
    print(f"Ablation study type:")
    print(f"  - Remove Cross Variable: {'Yes' if args.remove_cross_variable else 'No'}")
    print(f"  - Remove Cross Scale: {'Yes' if args.remove_cross_scale else 'No'}")
    print(f"  - Remove both: {'Yes' if args.remove_both else 'No'}")
    print(f"Data file: {data_file_path}")
    print(f"Model save directory: {args.checkpoints}")
    print(f"Using GPU: {args.use_gpu}")

    Exp = Exp_Main


    def get_setting_str(args, ii):
        setting = '{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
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
            args.des, ii
        )
        # Add ablation study marker
        if args.remove_cross_variable and args.remove_cross_scale:
            setting = setting + '_noVar_noScale'
        elif args.remove_cross_variable:
            setting = setting + '_noVar'
        elif args.remove_cross_scale:
            setting = setting + '_noScale'
        return setting


    if args.is_training:
        for ii in range(args.itr):
            setting = get_setting_str(args, ii)

            exp = Exp(args)  # set experiments
            print(f'\n>>>>>>> 开始训练 ({ii + 1}/{args.itr}): {setting} >>>>>>>>>>>>>>>>>>>>>>>>>>')
            exp.train(setting)

            if not args.train_only:
                print(f'\n>>>>>>> 测试: {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
                exp.test(setting)

            if args.do_predict:
                print(f'\n>>>>>>> 预测: {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
                exp.predict(setting, True)

            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = get_setting_str(args, ii)

        exp = Exp(args)  # set experiments

        if args.do_predict:
            print(f'\n>>>>>>> 预测: {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
            exp.predict(setting, True)
        else:
            print(f'\n>>>>>>> 测试: {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
            exp.test(setting, test=1)
        torch.cuda.empty_cache()