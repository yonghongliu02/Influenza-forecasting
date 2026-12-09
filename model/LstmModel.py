# import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from torch.utils.data import DataLoader, TensorDataset
import torch
from torch import nn
import copy
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.nn.functional as F
from torch.autograd import Variable
import math

class LstmDataset():
    def __init__(self, sequence_length=7, batch_size=2, pred_stamp=1):
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.pred_stamp = pred_stamp
        self.max = {}
        self.min = {}

    def _init_scaler(self, df_train):
        for c in df_train.columns:
            self.max[c] = np.max(df_train[c].values)
            self.min[c] = np.min(df_train[c].values)

    def get_scaler(self):
        return self.max, self.min

    def maxmin_normalization(self, df):
        data = copy.deepcopy(df)
        for c in df.columns:
            if c in self.max.keys():
                data[c] = (data[c] - self.min[c]) / max(self.max[c] - self.min[c], 1e-8)
            else:
                print("the columns ", c, " does not exist!")
        data = data.astype(np.float32)
        return data.values

    def inverse_normalization(self, df):
        for c in df.columns:
            df[c] = df[c] * (self.max[c] - self.min[c]) + self.min[c]
        return df

    def get_rate_scaler(self):
        return self.max['rate'], self.min['rate']

    def split_windows(self, data):
        x = []
        y = []
        for i in range(len(data) - self.sequence_length - self.pred_stamp + 1):
            _x = data[i:(i + self.sequence_length), :]
            _y = data[(i + self.sequence_length):(i + self.sequence_length + self.pred_stamp), -1]
            x.append(_x)
            y.append(_y)
        x, y = np.array(x), np.array(y)
        return x, y

    def to_tensor(self, data):
        return Variable(torch.Tensor(np.array(data)))

    def get_train_val_test_dataset(self, df, test_size=0, sample_rate=None, train_pure_data=False, validation=True):
        n = len(df)
        n_windows = n - test_size - self.sequence_length - self.pred_stamp + 1
        if n_windows < 2:
            raise ValueError("历史数据不足以构造训练和验证窗口。")
        n_val = max(1, math.ceil(n_windows * 0.1)) if validation else 0
        # 相邻9步标签会重叠；在训练/验证之间隔开 pred_stamp-1 个窗口。
        n_train = n_windows - n_val - (self.pred_stamp - 1) if validation else n_windows
        if n_train < 1:
            raise ValueError("历史数据太少，无法构造无标签重叠的验证集。")
        scaler_end = n_train + self.sequence_length + self.pred_stamp - 1
        self._init_scaler(df_train=df.iloc[:scaler_end, :])
        train_dataset = self.maxmin_normalization(df.iloc[:n - test_size, :])
        test_dataset = self.maxmin_normalization(df.iloc[n - test_size - self.sequence_length:, :])
        x_data, y_data = self.split_windows(train_dataset)
        x_test, y_test = self.split_windows(test_dataset)
        if sample_rate is not None:
            data_ind = np.random.choice(x_data.shape[0], size=int(x_data.shape[0] * sample_rate), replace=True)
            x_data_sample, y_data_sample = x_data[data_ind, :], y_data[data_ind]
        else:
            x_data_sample, y_data_sample = copy.deepcopy(x_data), copy.deepcopy(y_data)
        if sample_rate is not None and validation:
            raise ValueError("时间序列验证不能在随机抽样后划分；请使用 sample_rate=None。")
        if validation:
            x_train, y_train = x_data_sample[:n_train], y_data_sample[:n_train]
            x_val, y_val = x_data_sample[-n_val:], y_data_sample[-n_val:]
        else:
            x_train, y_train = x_data_sample, y_data_sample
            x_val, y_val = x_data_sample, y_data_sample
        x_data, y_data = self.to_tensor(x_data), self.to_tensor(y_data)
        x_train, y_train = self.to_tensor(x_train), self.to_tensor(y_train)
        x_val, y_val = self.to_tensor(x_val), self.to_tensor(y_val)
        x_test, y_test = self.to_tensor(x_test), self.to_tensor(y_test)
        train_dataset = TensorDataset(x_train, y_train)
        if self.batch_size > 0:
            train_dataloader = DataLoader(dataset=train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)
            val_datadict = {'x_data': x_val, 'y_data': y_val}
            test_datadict = {'x_data': x_test, 'y_data': y_test}
            if train_pure_data is True:
                train_datadict = {'x_data': x_data, 'y_data': y_data}
                return train_dataloader, val_datadict, test_datadict, train_datadict
            return train_dataloader, val_datadict, test_datadict
        else:
            train_datadict = {'x_data': x_train, 'y_data': y_train}
            val_datadict = {'x_data': x_val, 'y_data': y_val}
            test_datadict = {'x_data': x_test, 'y_data': y_test}
            return train_datadict, val_datadict, test_datadict

    def get_all_dataset(self, df, test_size=0):
        n = df.shape[0]
        self._init_scaler(df_train=df.iloc[0:(n - test_size), :])
        _dataset = self.maxmin_normalization(df)
        x_data, y_data = self.split_windows(_dataset)
        x_data, y_data = self.to_tensor(x_data), self.to_tensor(y_data)
        my_dataset = TensorDataset(x_data, y_data)
        data_dict = {'x_data': x_data, 'y_data': y_data}
        if self.batch_size > 0:
            my_dataloader = DataLoader(dataset=my_dataset, batch_size=self.batch_size, shuffle=False, drop_last=False)
            return my_dataloader, data_dict
        else:
            return data_dict


class LstmModel(nn.Module):
    def __init__(self, input_dim, output_dim, sequence_dim, mid_dim=8, hidden_lstm_layers=3,
                 dropout_rate=0.5, num_directions=1, MCDropout=0.5):
        super(LstmModel, self).__init__()
        self.input_dim = input_dim
        self.hidden_size = mid_dim
        self.hidden_lstm_layers = hidden_lstm_layers
        self.sequence_dim = sequence_dim
        self.num_directions = num_directions
        if num_directions == 1:
            self.bidirectional = False
        else:
            self.bidirectional = True
        self.MCDropout = MCDropout
        self.lstm = nn.LSTM(input_size=input_dim
                            , hidden_size=mid_dim
                            , num_layers=hidden_lstm_layers
                            , batch_first=True
                            , dropout=dropout_rate
                            , bidirectional=self.bidirectional
                            )
        self.pred = nn.Sequential(
            nn.Linear(mid_dim * self.num_directions, output_dim)
        )

    def MC_dropout(self, x):
        return F.dropout(x, p=self.MCDropout, training=True, inplace=True)

    def forward(self, input):
        batch_size = input.size(0)
        h_0 = torch.zeros(
            self.num_directions * self.hidden_lstm_layers,
            batch_size, self.hidden_size, device=input.device
        )
        c_0 = torch.zeros(
            self.num_directions * self.hidden_lstm_layers,
            batch_size, self.hidden_size, device=input.device
        )
        output_y, _ = self.lstm(input, (h_0, c_0))
        if self.MCDropout is not None:
            output_y = self.MC_dropout(output_y.clone())
        pred_y = self.pred(output_y.clone())
        pred_y = pred_y[:, -1, :].clone()
        return pred_y


class LstmTrain():
    def __init__(self, model):
        self.model = model
        self.best_epoch = 0
        self.best_val_loss = float("inf")

    def train(self, train_dataloader, val_datadict, num_epochs, lr=5e-3,
              early_stopping=None, loss_weight=None, verboose=0,
              loss_type='default'):
        if loss_type == 'peak_aware':
            loss_function = self.loss_func_peak_aware
        elif loss_weight is None:
            loss_function = self.loss_func_single
        else:
            loss_function = self.loss_func_apart

        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = ReduceLROnPlateau(optimizer, 'min')

        iter = 0
        best_model = None
        min_val_loss = 1e6
        val_loss = 1e8
        min_train_loss = 1e8
        early_stopping_counter = 0

        for epochs in range(num_epochs):
            self.model.train()
            train_loss = []
            for i, (batch_x, batch_y) in enumerate(train_dataloader):
                pred_y = self.model(batch_x)
                loss = loss_function(batch_y, pred_y, loss_weight)
                train_loss.append(loss.item())
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                iter = iter + 1

            val_loss = self.get_val_loss(
                val_datadict['x_data'], val_datadict['y_data'],
                loss_weight, loss_type=loss_type
            )
            val_loss = float(val_loss)
            if not np.isfinite(val_loss):
                raise FloatingPointError("验证损失非有限值，请检查输入数据。")
            scheduler.step(val_loss)

            if val_loss < min_val_loss:
                self.best_epoch = epochs + 1
                self.best_val_loss = val_loss
                min_val_loss = val_loss
                min_train_loss = np.mean(train_loss)
                best_model = copy.deepcopy(self.model)
                early_stopping_counter = 0
            else:
                early_stopping_counter = early_stopping_counter + 1

            if verboose == 2:
                if epochs % 10 == 0:
                    print("epoch: %d, iter: %d, train_loss: %1.6f, val_loss: %1.6f, best val_loss: %1.6f" % (
                        epochs + 1, iter, np.mean(train_loss), val_loss, min_val_loss))

            if early_stopping is not None and early_stopping_counter > early_stopping:
                if verboose == 2 or verboose == 1:
                    print("early stopping at epoches: %d. iter: %d, best val_loss: %1.6f" % (
                        epochs + 1, iter, min_val_loss))
                break

            self.model.train()

        if best_model is not None:
            if verboose == 2:
                print("min validation loss = %1.7f" % (min_val_loss))
            self.model = best_model

    def loss_func_peak_aware(self, y_true, y_pred, loss_weight=None):
        # 目标是归一化后的 log(rate)，不再放大100倍。
        base = (y_pred - y_true) ** 2
        peak_weight = 1.0 + 2.0 * torch.sigmoid((y_true - 0.7) / 0.1)
        return (base * peak_weight).mean()

    def loss_func_apart(self, y_true, y_pred, loss_weight=[0.5, 0.5]):
        if len(loss_weight) != y_true.shape[1]:
            raise Exception('weight and prediction has no same length')
        criterion = nn.SmoothL1Loss(size_average=True)
        loss_ = torch.Tensor([0.0])
        for i in range(len(loss_weight)):
            loss_t = criterion(y_true[:, i:(i + 1)], y_pred[:, i:(i + 1)])
            loss_ = loss_ + loss_t
        return loss_

    def loss_func_single(self, y_true, y_pred, loss_weight=None):
        criterion = nn.SmoothL1Loss(size_average=True)
        return criterion(y_true, y_pred)

    def get_val_loss(self, x_val, y_val, loss_weight, loss_type='default'):
        self.model.eval()
        with torch.no_grad():
            y_pred = self.model(x_val)
        if loss_type == 'peak_aware':
            val_loss = self.loss_func_peak_aware(y_val, y_pred, loss_weight)
        elif loss_weight is None:
            val_loss = self.loss_func_single(y_val, y_pred, loss_weight)
        else:
            val_loss = self.loss_func_apart(y_val, y_pred, loss_weight)
        return val_loss

    def predict_xy(self, x_data, y_data):
        self.model.eval()
        with torch.no_grad():
            y_pred = self.model(x_data)
        return y_data.data.cpu().numpy(), y_pred.data.cpu().numpy()

    def output_model(self):
        return self.model