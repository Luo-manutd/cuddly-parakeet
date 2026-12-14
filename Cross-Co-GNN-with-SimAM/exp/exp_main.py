from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import CoGNN
from models.CoGNN_ablation import Model_no_attention, Model_no_crossvar, Model_no_crossscale, Model_no_both
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop
from utils.metrics import metric
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')


# ★ 改动1/6：分位数损失类
class PinballLoss(nn.Module):
    """pred [B,L,Q] vs true [B,L,1] 自动广播"""
    def __init__(self, quantiles):
        super(PinballLoss, self).__init__()
        self.quantiles = quantiles

    def forward(self, pred, true):
        q = torch.tensor(self.quantiles, dtype=pred.dtype, device=pred.device)
        true = true.expand_as(pred)
        err = true - pred
        return torch.mean(torch.maximum(q * err, (q - 1) * err))


class MultiTaskLoss(nn.Module):
    """路线C：功率 + 风速 + 阵风 + 分位数 + 稀疏正则"""
    def __init__(self, quantiles, lam_w=0.5, lam_g=0.5, lam_q=1.0, lam_s=1e-4):
        super(MultiTaskLoss, self).__init__()
        self.quantiles = quantiles
        self.lam_w = lam_w
        self.lam_g = lam_g
        self.lam_q = lam_q
        self.lam_s = lam_s
        self.mse = nn.MSELoss()
        self.pinball = PinballLoss(quantiles)

    def forward(self, preds, trues, adjs=None):
        # preds: (power, wind, gust[, quantile])
        # trues: (y_power, y_wind, y_gust)
        power, wind, gust = preds[0], preds[1], preds[2]
        y_power, y_wind, y_gust = trues
        L = self.mse(power, y_power)
        L = L + self.lam_w * self.mse(wind, y_wind)
        L = L + self.lam_g * self.mse(gust, y_gust)
        if len(preds) == 4:
            L = L + self.lam_q * self.pinball(preds[3], y_power)
        if adjs is not None and self.lam_s > 0:
            L = L + self.lam_s * sum(a.abs().mean() for a in adjs)
        return L


class Exp_Main(Exp_Basic):
    # ★ 改动2/6：__init__（quantile_mode 必须在 super 之前设置）
    def __init__(self, args):
        args.quantile_mode = (getattr(args, 'loss', 'mse') == 'pinball')
        super(Exp_Main, self).__init__(args)
        self.loss_selection = args.loss
        self.quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        self.finetune_mode = getattr(args, 'finetune_mode', False)

    def _joint_targets(self, batch_y):
        p = batch_y[:, -self.args.pred_len:, -1:]
        w = batch_y[:, -self.args.pred_len:, self.args.wind_channel:self.args.wind_channel + 1]
        g = batch_y[:, -self.args.pred_len:, self.args.gust_channel:self.args.gust_channel + 1]
        return (p, w, g)

    def _joint_adjs(self):
        adjs = []
        for layer in self.model.layers:
            if hasattr(layer, 'scale_block'):
                adjs.append(layer.scale_block.time_graph.forward())
            if hasattr(layer, 'var_block'):
                adjs.append(layer.var_block.var_graph.forward())
        return adjs

    def _build_model(self):
        model_dict = {
            'CoGNN': CoGNN,
            'CoGNN_no_attention': Model_no_attention,
            'CoGNN_no_crossvar': Model_no_crossvar,
            'CoGNN_no_crossscale': Model_no_crossscale,
            'CoGNN_no_both': Model_no_both
        }
        if self.args.model in ['CoGNN_no_attention', 'CoGNN_no_crossvar',
                               'CoGNN_no_crossscale', 'CoGNN_no_both']:
            model = model_dict[self.args.model](self.args).float()
        else:
            model = model_dict[self.args.model].Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        if self.finetune_mode:
            # 只优化 requires_grad=True 的参数
            params = filter(lambda p: p.requires_grad, self.model.parameters())
            model_optim = optim.NAdam(params, lr=self.args.learning_rate)
        else:
            model_optim = optim.NAdam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        if getattr(self.args, 'joint_mode', False):
            return MultiTaskLoss(
                self.quantiles,
                lam_w=self.args.lam_w,
                lam_g=self.args.lam_g,
                lam_q=self.args.lam_q,
                lam_s=self.args.lam_s,
            )
        if self.loss_selection == 'mae':
            criterion = nn.L1Loss()
        elif self.loss_selection == 'SmoothL1Loss':
            criterion = nn.SmoothL1Loss()
        elif self.loss_selection == 'pinball':
            criterion = PinballLoss(self.quantiles)
        else:
            criterion = nn.MSELoss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model or 'GNN' in self.args.model or 'CoGNN' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model or 'GNN' in self.args.model or 'CoGNN' in self.args.model:
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                # ★ 统一后处理：先判 joint，再决定是否切片
                if getattr(self.args, 'joint_mode', False):
                    y_power, y_wind, y_gust = self._joint_targets(batch_y)
                    loss = criterion(outputs, (y_power, y_wind, y_gust), None)
                    total_loss.append(loss.item())
                else:
                    if self.args.quantile_mode:
                        outputs = outputs[:, -self.args.pred_len:, :]
                        batch_y = batch_y[:, -self.args.pred_len:, -1:].to(self.device)
                    else:
                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    pred = outputs.detach().cpu()
                    true = batch_y.detach().cpu()
                    loss = criterion(pred, true)
                    total_loss.append(loss.item())

        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    # ★ 收集某数据集（val/test）的分位数预测与真值，供 CQR 校准用
    def _collect_quantile(self, flag):
        data, loader = self._get_data(flag=flag)
        qs, ys = [], []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                if 'Linear' in self.args.model or 'GNN' in self.args.model or 'CoGNN' in self.args.model:
                    outputs = self.model(batch_x)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                if getattr(self.args, 'joint_mode', False):
                    if self.args.quantile_mode:
                        outputs = outputs[3]
                    else:
                        outputs = outputs[0]
                if self.args.quantile_mode:
                    outputs = outputs[:, -self.args.pred_len:, :]
                    batch_y = batch_y[:, -self.args.pred_len:, -1:]
                else:
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                qs.append(outputs.detach().cpu().numpy())
                ys.append(batch_y.detach().cpu().numpy())
        return np.concatenate(qs, axis=0), np.concatenate(ys, axis=0)

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        if not self.args.train_only:
            vali_data, vali_loader = self._get_data(flag='val')
            test_data, test_loader = self._get_data(flag='test')
        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        # ★ 新增：微调模式
        if self.finetune_mode:
            # 1. 加载源站 checkpoint
            if getattr(self.args, 'load_ckpt', ''):
                state = torch.load(self.args.load_ckpt, map_location='cpu')
                if isinstance(state, dict) and 'model' in state and 'epoch' in state:
                    state = state['model']
                self.model.load_state_dict(state, strict=False)
                print(f'[finetune] Loaded source checkpoint from {self.args.load_ckpt}')
            # 2. 冻结主干，只训练 proj_out 和 proj_time
            for name, param in self.model.named_parameters():
                if 'layers.0' in name:
                    param.requires_grad = False
            n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            n_total = sum(p.numel() for p in self.model.parameters())
            print(f'[finetune] Trainable params: {n_trainable} / {n_total} ({100*n_trainable/n_total:.1f}%)')
            # 3. 微调时用更小的 lr 和更少的 epoch
            self.args.train_epochs = getattr(self.args, 'finetune_epochs', 5)

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model or 'GNN' in self.args.model or 'CoGNN' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model or 'GNN' in self.args.model or 'CoGNN' in self.args.model:
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_y)

                # ★ 统一后处理：先判 joint，再决定是否切片
                if getattr(self.args, 'joint_mode', False):
                    y_power, y_wind, y_gust = self._joint_targets(batch_y)
                    adjs = self._joint_adjs()
                    loss = criterion(outputs, (y_power, y_wind, y_gust), adjs)
                else:
                    if self.args.quantile_mode:
                        outputs = outputs[:, -self.args.pred_len:, :]
                        batch_y = batch_y[:, -self.args.pred_len:, -1:]
                    else:
                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                    loss = criterion(outputs, batch_y)
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()
                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()
            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            if not self.args.train_only:
                vali_loss = self.vali(vali_data, vali_loader, criterion)
                test_loss = self.vali(test_data, test_loader, criterion)
                print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                    epoch + 1, train_steps, train_loss, vali_loss, test_loss))
                early_stopping(vali_loss, self.model, path)
            else:
                print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f}".format(epoch + 1, train_steps, train_loss))
                early_stopping(train_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break
            adjust_learning_rate(model_optim, epoch + 1, self.args)
        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))
        preds = []
        trues = []
        inputx = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model or 'GNN' in self.args.model or 'CoGNN' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model or 'GNN' in self.args.model or 'CoGNN' in self.args.model:
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                # ★ joint_mode 下：分位数模式取分位数头，否则取 power 头
                if getattr(self.args, 'joint_mode', False):
                    if self.args.quantile_mode:
                        outputs = outputs[3]
                    else:
                        outputs = outputs[0]

                # ★ 改动6a：test 循环内切片分支
                if self.args.quantile_mode:
                    outputs = outputs[:, -self.args.pred_len:, :]
                    batch_y = batch_y[:, -self.args.pred_len:, -1:]
                else:
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:]

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                pred = outputs
                true = batch_y
                preds.append(pred)
                trues.append(true)
                inputx.append(batch_x.detach().cpu().numpy())
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    # ★ 分位数模式下可视化画中位数通道（index 2 = τ0.5）
                    ch = 2 if self.args.quantile_mode else -1
                    pd_v = np.concatenate((input[0, :, -1], pred[0, :, ch]), axis=0)
                    visual(gt, pd_v, os.path.join(folder_path, str(i) + '.pdf'))
                if self.args.test_flop:
                    test_params_flop((batch_x.shape[1], batch_x.shape[2]))
                    exit()
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputx = np.concatenate(inputx, axis=0)
        print(preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        inputx = inputx.reshape(-1, inputx.shape[-2], inputx.shape[-1])
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        # ★ 改动6b：分位数汇总指标（pinball / rmse_p50 / CR80 / MIW80）
        if self.args.quantile_mode:
            q = self.quantiles
            qarr = np.asarray(q, dtype=preds.dtype)
            i10, i50, i90 = q.index(0.1), q.index(0.5), q.index(0.9)
            p50 = preds[..., i50:i50 + 1]
            mae, mse, rmse, mape, mspe, rse, corr = metric(p50, trues)
            lo, hi = preds[..., i10], preds[..., i90]
            cr80 = np.mean((trues[..., 0] >= lo) & (trues[..., 0] <= hi))
            miw80 = np.mean(hi - lo)
            err = trues - preds
            pin = np.mean(np.maximum(qarr * err, (qarr - 1) * err))
            print('pinball:{:.6f}, rmse_p50:{:.6f}, mae_p50:{:.6f}, CR80:{:.4f}, MIW80:{:.6f}'.format(
                pin, rmse, mae, cr80, miw80))
            f = open("result.txt", 'a')
            f.write(setting + " \n")
            f.write('pinball:{}, rmse_p50:{}, mae_p50:{}, CR80:{}, MIW80:{}'.format(
                pin, rmse, mae, cr80, miw80))
            f.write('\n\n')
            f.close()
            np.save(folder_path + 'pred_quantile.npy', preds)
            np.save(folder_path + 'true.npy', trues)
            val_pred, val_true = self._collect_quantile(flag='val')
            np.save(folder_path + 'val_pred_quantile.npy', val_pred)
            np.save(folder_path + 'val_true.npy', val_true)
            print('val quantile saved:', val_pred.shape, val_true.shape)
            return
        # ---- 以下为原点预测流程（普通模式原样保留）----
        mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
        print('rmse:{}, mae:{}'.format(rmse, mae))
        f = open("result.txt", 'a')
        f.write(setting + " \n")
        f.write('rmse:{}, mae:{}, rse:{}, corr:{}'.format(rmse, mae, rse, corr))
        f.write('\n')
        f.write('\n')
        f.close()
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)
        return

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')
        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))
        preds = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                dec_inp = torch.zeros([batch_y.shape[0], self.args.pred_len, batch_y.shape[2]]).float().to(batch_y.device)
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model or 'GNN' in self.args.model or 'CoGNN' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model or 'GNN' in self.args.model or 'CoGNN' in self.args.model:
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                if getattr(self.args, 'joint_mode', False):
                    if self.args.quantile_mode:
                        outputs = outputs[3]
                    else:
                        outputs = outputs[0]
                pred = outputs.detach().cpu().numpy()
                preds.append(pred)
        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        if (pred_data.scale):
            preds = pred_data.inverse_transform(preds)
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        np.save(folder_path + 'real_prediction.npy', preds)
        pd.DataFrame(np.append(np.transpose([pred_data.future_dates]), preds[0], axis=1),
                     columns=pred_data.cols).to_csv(folder_path + 'real_prediction.csv', index=False)
        return