"""
Direct multi-horizon GRU (Weighted)
Yearly rolling
Point forecasting only

Changes:
- Absenteeism is smoothed (rolling mean) to avoid single-week spikes.
- Absenteeism during holiday weeks is masked (forward-filled) to prevent
  the model from treating holiday-related reporting changes as outbreaks.
- Learning rate reduced (0.003 -> 0.001) and hidden layers reduced (2 -> 1)
  to prevent premature overreaction to absenteeism signals.
- Added per-horizon and peak-week diagnostics.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import random
import torch
import copy
import os
import sys

# 路径
current_dir = os.getcwd()
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from datetime import datetime, timedelta
from model.GRUModel import GRUDataset, GRUModel, GRUWeightedTrain
from tools.data import DataTool
from torch.utils.data import DataLoader, TensorDataset

###############################################
# 0. 固定随机种子（点估计非常重要）
###############################################
SEED = 2023
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

###############################################
# 1. 基本配置
###############################################
model_name = 'GRU_direct_multioutput_weighted_rolling'
mode = 'test8_2023_add'

seq_length = 14
pred_horizon = 9

mid_dim = 64
hidden_layers = 1      # 2 -> 1, 降低复杂度
dropout_rate = 0.1
lr = 0.001             # 0.003 -> 0.001, 降低学习率
batch_size = 8
num_epochs = 500
early_stopping = 100

###############################################
# 2. 数据读取
###############################################
start_time = datetime.now()

pwd = os.path.abspath(os.path.dirname(os.getcwd()))
path = pwd + '/Data/deep_learn_data1022_0121.csv'

col_list = [
    'mean_temperature',
    'rh', "absenteeism", "holiday",
    'rate'
]

dr = DataTool()
df_o = dr.data_output(path, col_list, mode='log')
df = copy.deepcopy(df_o)
df = df.loc[df.index >= pd.Timestamp('2022-9-1')].copy()
df = df.dropna(subset=col_list).copy()

# ================= 新增：缺勤数据预处理 =================
if 'absenteeism' in df.columns:
    # 1. 平滑：消除单周毛刺，避免 GRU 过度反应
    df['absenteeism'] = df['absenteeism'].rolling(window=2, min_periods=1).mean()
    
    # 2. 掩码：假期周的缺勤不可靠（不上学），用前一周的值填充
    if 'holiday' in df.columns:
        df.loc[df['holiday'] > 0, 'absenteeism'] = np.nan
        df['absenteeism'] = df['absenteeism'].ffill().fillna(0)
# ========================================================

###############################################
# 3. 单次 rolling 预测
###############################################
def get_saliency_df(model, x_test, feature_columns, test_start, pred_horizon):
    """沿用原 GRU 的逐步长绝对梯度求和及 CSV 列格式。"""
    model.eval()
    parameter = next(model.parameters())
    x = torch.as_tensor(x_test, device=parameter.device, dtype=parameter.dtype)
    x = x.detach().clone().requires_grad_(True)
    n_features = len(feature_columns)
    if x.ndim != 3:
        raise ValueError('Saliency requires a three-dimensional GRU input')
    if x.shape[1:] == (seq_length, n_features):
        sequence_first = True
    elif x.shape[1:] == (n_features, seq_length):
        sequence_first = False
    else:
        raise ValueError('GRU input dimensions do not match feature names and sequence length')

    feature_names = [
        f'{col}_{lag}d' for col in feature_columns
        for lag in range(seq_length, 0, -1)
    ]
    saliency_df = pd.DataFrame({'feature_name': feature_names})
    # CUDA 的 cuDNN RNN 在 eval 模式下不支持反向传播，使用可求梯度的实现。
    with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
        predictions = model(x)
        for horizon_idx in range(pred_horizon):
            gradient, = torch.autograd.grad(
                predictions[:, horizon_idx].sum(), x,
                retain_graph=(horizon_idx < pred_horizon - 1)
            )
            saliency = gradient.abs()
            # 导出按“变量、滞后”排列，使数值与原格式的 feature_name 一一对应。
            if sequence_first:
                saliency = saliency.transpose(1, 2)
            saliency_flat = saliency.flatten(start_dim=1)
            valid_samples = max(0, saliency_flat.shape[0] - pred_horizon - 1)
            selected = saliency_flat[:valid_samples] if valid_samples > 0 else saliency_flat
            saliency_df[f'week{horizon_idx}'] = selected.sum(dim=0).detach().cpu().numpy()
    saliency_df['date'] = test_start
    return saliency_df


def one_rolling(df, test_start, test_end, pred_horizon, exp_mode=True):

    # 使用 test_end 之前的数据
    df_t = copy.deepcopy(df.loc[df.index <= pd.to_datetime(test_end), :])

    # 测试集长度
    test_size = df_t.loc[df_t.index > test_start, :].shape[0]

    # 真实值（评估用）
    df_test = copy.deepcopy(df_t.loc[df_t.index >= test_start, :])
    re_test = dr.origin_re_output(
        df_test,
        left_len=0,
        pred_len=pred_horizon,
        exp_mode=exp_mode
    )

    ###########################################
    # Dataset
    ###########################################
    data_deal = GRUDataset(
        sequence_length=seq_length,
        batch_size=batch_size,
        pred_stamp=pred_horizon
    )

    train_dataloader, val_datadict, test_datadict = \
        data_deal.get_train_val_test_dataset(
            copy.deepcopy(df_t),
            test_size=test_size,
            sample_rate=None
        )

    rate_max, rate_min = data_deal.get_rate_scaler()

    x_test = test_datadict['x_data']
    y_test = test_datadict['y_data']

    ###########################################
    # Model
    ###########################################
    input_dim = df.shape[1]
    output_dim = pred_horizon

    model = GRUModel(
        input_dim=input_dim,
        output_dim=output_dim,
        sequence_dim=seq_length,
        mid_dim=mid_dim,
        hidden_layers=hidden_layers,
        dropout_rate=dropout_rate,
        bidirectional=False,
        MCDropout=None
    )

    model_train = GRUWeightedTrain(model)

    model_train.train(
        train_dataloader,
        val_datadict,
        num_epochs=num_epochs,
        lr=lr,
        early_stopping=early_stopping,
        verboose=2
    )

    ###########################################
    # Predict
    ###########################################
    _, y_test_pred = model_train.predict_xy(x_test, y_test)
    # shape: [n_sample, pred_horizon]

    # 转 numpy 并反归一化 + exp
    y_test_pred = np.asarray(y_test_pred)
    y_test_np = np.asarray(y_test)
    if isinstance(y_test_np, torch.Tensor):
        y_test_np = y_test_np.detach().cpu().numpy()

    y_test_pred = y_test_pred * (rate_max - rate_min) + rate_min
    y_test_pred = np.exp(y_test_pred)
    y_test_np = y_test_np * (rate_max - rate_min) + rate_min
    y_test_np = np.exp(y_test_np)

    ###########################################
    # 诊断打印
    ###########################################
    horizon_mse = ((y_test_pred - y_test_np) ** 2).mean(axis=0)
    print('Horizon MSE (week_ahead=0..%d):' % (pred_horizon - 1),
          np.round(horizon_mse, 4))

    y0_true = y_test_np[:, 0]
    top_idx = np.argsort(y0_true)[-5:]
    print('Top-5 peak weeks (true vs pred, horizon 0):')
    for idx in top_idx:
        print(f'  true={y0_true[idx]:.3f}, pred={y_test_pred[idx, 0]:.3f}, '
              f'ratio={y_test_pred[idx, 0] / y0_true[idx]:.3f}')

    # 使用本轮训练后的模型计算重要性，不改变新版训练和预测设置。
    saliency_df = get_saliency_df(
        model_train.output_model(), x_test, df.columns.tolist(),
        test_start, pred_horizon
    )

    ###########################################
    # 组织输出
    ###########################################
    re_test_pred = []
    for k in range(pred_horizon):
        tmp = pd.DataFrame(
            y_test_pred[:, k],
            columns=['point']
        )
        tmp['week_ahead'] = k
        re_test_pred.append(tmp)

    re_test_pred = pd.concat(re_test_pred, ignore_index=True)
    re_test = pd.concat([re_test, re_test_pred[['point']]], axis=1)

    return re_test, saliency_df

###############################################
# 4. Yearly rolling
###############################################
test_start_date = pd.to_datetime('2023-07-01')

rolling_dates = [
    test_start_date + timedelta(days=52 * 7 * i)
    for i in range(20)
    if test_start_date + timedelta(days=52 * 7 * i)
    < (pd.to_datetime('2026-06-22') - timedelta(days=(pred_horizon - 1) * 7))
]

rolling_dates.append(
    pd.to_datetime('2026-06-22') - timedelta(days=(pred_horizon - 1) * 7)
)

re_test_total = pd.DataFrame()
saliency_total = pd.DataFrame()

for i in range(len(rolling_dates) - 1):
    test_start = rolling_dates[i]
    test_end = rolling_dates[i + 1] + timedelta(days=(pred_horizon - 1) * 7)

    print(
        f'Rolling {i}: test_start={test_start}, test_end={test_end}'
    )

    re_test, saliency_df = one_rolling(
        df,
        test_start,
        test_end,
        pred_horizon
    )

    saliency_total = pd.concat([saliency_total, saliency_df], axis=0)

    # 每个年度只保留本轮负责的预测起点：[test_start, next_start)。
    re_test = re_test.copy()
    re_test['date'] = pd.to_datetime(re_test['date'])
    date_origin = (
        re_test['date']
        - pd.to_timedelta(re_test['week_ahead'] * 7, unit='D')
    )
    keep = (
        (date_origin >= rolling_dates[i]) &
        (date_origin < rolling_dates[i + 1])
    )
    re_test = re_test.loc[keep].reset_index(drop=True)

    if re_test.empty:
        raise ValueError(f'第 {i} 轮筛选后没有预测，请检查日期与数据处理函数。')
    if re_test[['date', 'week_ahead']].isna().any().any():
        raise ValueError(f'第 {i} 轮存在缺失目标日期或预测步长。')

    dup_current = re_test.duplicated(['date', 'week_ahead'], keep=False)
    if dup_current.any():
        print(re_test.loc[dup_current].head(30))
        raise ValueError(f'第 {i} 轮内部存在重复，请检查单轮数据生成函数。')

    re_test_total = pd.concat([re_test_total, re_test], ignore_index=True)
    dup_total = re_test_total.duplicated(['date', 'week_ahead'], keep=False)
    if dup_total.any():
        print(re_test_total.loc[dup_total].head(30))
        raise ValueError(f'第 {i} 轮汇总后存在重复，请检查是否重复运行或拼接。')

    kept_origins = (
        re_test['date']
        - pd.to_timedelta(re_test['week_ahead'] * 7, unit='D')
    )
    print('本轮保留的预测起点：', kept_origins.min(), '至', kept_origins.max())
    print('本轮记录数：', len(re_test), '；累计重复记录数：0')

# 保存前再次检查唯一性；不会通过直接去重来隐藏不同预测值。
assert not re_test_total.duplicated(['date', 'week_ahead']).any()

###############################################
# 5. 后处理 & 保存
###############################################
re_test_total['point'] = np.exp(re_test_total['point']) / 10
re_test_total['true'] = np.exp(re_test_total['true']) / 10

re_test_total['point_avg'] = re_test_total['point']
dr.point_write(
    re=re_test_total,
    origin_path=pwd,
    mode=mode,
    model_name=model_name
)

# 与原 GRU 文件一致：只增加同名、同列格式的重要性 CSV。
fi_path = pwd + f'/Results/FI_add/fi_{model_name}_{mode}.csv'
saliency_total.to_csv(fi_path, index=False)

end_time = datetime.now()
print(
    f'Finished {model_name}, running time = {(end_time-start_time).seconds} seconds'
)