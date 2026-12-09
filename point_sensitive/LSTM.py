"""
Direct multi-horizon LSTM
Yearly rolling
Point forecasting only
Raw-date truth export; holiday-aware absenteeism preprocessing.
Original yearly rolling, architecture, and training parameters retained.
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
sys.path.append(".")

from datetime import datetime, timedelta
from model.LstmModel import LstmDataset, LstmModel, LstmTrain
from tools.data import DataTool


# 仅覆盖损失函数，兼容你原来的 model/LstmModel.py；不需要换模型文件。
class LstmTrainNormalizedPeak(LstmTrain):
    def loss_func_peak_aware(self, y_true, y_pred, loss_weight=None):
        # y_true 保持归一化尺度，不再乘100。
        base = (y_pred - y_true) ** 2
        peak_weight = 1.0 + 2.0 * torch.sigmoid((y_true - 0.7) / 0.1)
        return (base * peak_weight).mean()


###############################################
# 0. 固定随机性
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
model_name = 'LSTM_direct_multioutput_rolling'
mode = 'test82'  # 输出标记：与后疫情结果区分

# 历史训练数据从2013年开始；2015—2021年为滚动预测期。

test_start_date = pd.Timestamp('2015-07-06')
target_end_date = pd.Timestamp('2021-06-27')  # 2021年最后一个周一，可按研究窗口修改

seq_length = 8       # 14 → 8，缩短输入窗口
pred_horizon = 9     # 保留，仍然预测0–8周

mid_dim = 32        # 64 → 32，减少模型参数
hidden_layers = 1
dropout_rate = 0.1
lr = 0.001
batch_size = 8      # 16 → 8
num_epochs = 500
early_stopping = None

train_seeds = [2023, 2024, 2025]


RATE_DIVISOR = 10.0

###############################################
# 2. 数据读取与特征工程
###############################################
pwd = os.path.abspath(os.path.dirname(os.getcwd()))
path = pwd + '/Data/deep_learn_data1022_0121.csv'

base_cols = [
    'mean_temperature',
    'rh', 
    'rate_origin'
]

dr = DataTool()
df_o = dr.data_output(
    path, base_cols,
    y_col='rate_origin',
    mode='log'
)

df_o = df_o.rename(columns={'rate_origin': 'rate'})
base_cols = ['mean_temperature', 'rh', 'rate']

# 直接按日期恢复 CSV 的 rate，避免 log -> exp 往返及 float32 标签误差。
# 训练继续使用 CSV 中的 rate 尺度，与原 LSTM 一致。
raw = pd.read_csv(path)
raw['date'] = pd.to_datetime(raw['date'], errors='raise')
raw['rate'] = pd.to_numeric(raw['rate_origin'], errors='raise')
if raw['date'].isna().any() or raw['date'].duplicated().any():
    raise ValueError('原始数据日期缺失或重复，请先核对。')
raw_rate = raw.set_index('date')['rate'].sort_index()

df_o.index = pd.to_datetime(df_o.index, errors='raise')
if df_o.index.isna().any() or df_o.index.duplicated().any():
    raise ValueError('DataTool 输出日期缺失或重复，请先核对。')
df_o = df_o.sort_index()
df_o['rate'] = raw_rate.reindex(df_o.index).to_numpy(dtype=np.float64)

def observed_true(dates):
    """按目标日期取真实值；与 GRU 的最终 exp(rate)/10 尺度一致。"""
    dates = pd.DatetimeIndex(pd.to_datetime(dates, errors='raise'))
    rates = raw_rate.reindex(dates).to_numpy(dtype=np.float64)
    if not np.isfinite(rates).all():
        raise ValueError('输出目标日期缺少有效的原始 rate，请核对日期对齐。')
    values = np.exp(rates) / RATE_DIVISOR
    if not np.isfinite(values).all():
        raise ValueError('真实值反变换出现非有限值，请核对原始 rate。')
    return values

df = df_o[base_cols].copy()
if df.empty or not np.isfinite(df['rate'].to_numpy(dtype=float)).all():
    raise ValueError('训练数据为空或 rate 缺失/非有限；不自动填补结局。')
if len(df) > 1 and not (df.index.to_series().diff().iloc[1:] == pd.Timedelta(days=7)).all():
    raise ValueError('训练数据不是连续周序列，请先核对缺周或日期间隔。')

# 假期周缺勤不可靠：先屏蔽，再用既往有效观测填补，最后作两周平滑。
# 仅使用当周及以前数据，不使用后向填补。
if 'absenteeism' in df.columns:
    if 'holiday' in df.columns:
        df.loc[df['holiday'] > 0, 'absenteeism'] = np.nan
    df['absenteeism'] = df['absenteeism'].ffill().fillna(0)
    df['absenteeism'] = df['absenteeism'].rolling(window=2, min_periods=1).mean()

feature_cols = [c for c in base_cols if c != 'rate']
df[feature_cols] = df[feature_cols].ffill().fillna(0)
if not np.isfinite(df.to_numpy(dtype=float)).all():
    raise ValueError('特征中存在非有限值，请检查原始数据。')
col_list = base_cols

###############################################
# 3. 单次 rolling 预测
###############################################
def one_rolling(df, test_start, test_end, pred_horizon):
    df_t = copy.deepcopy(df.loc[df.index <= pd.to_datetime(test_end), :])
    test_size = df_t.loc[df_t.index >= test_start, :].shape[0]

    df_test = copy.deepcopy(df_t.loc[df_t.index >= test_start, :])
    # 保留 DataTool 的日期/步长结构；真实值最终按原始 CSV 的目标日期匹配。
    re_test = dr.origin_re_output(
        df_test, left_len=0, pred_len=pred_horizon, exp_mode=False
    )

    data_deal = LstmDataset(
        sequence_length=seq_length,
        batch_size=batch_size,
        pred_stamp=pred_horizon
    )

    train_dataloader, val_datadict, test_datadict = \
        data_deal.get_train_val_test_dataset(
            copy.deepcopy(df_t),
            test_size=test_size,
            sample_rate=None,
            validation=False
        )

    rate_max, rate_min = data_deal.get_rate_scaler()

    if not np.isfinite([rate_max, rate_min]).all() or rate_max <= rate_min:
        raise ValueError('目标归一化范围无效，请检查本轮训练数据。')
    # 取消目标乘100，直接使用原来的归一化训练数据。

    x_test = test_datadict['x_data']
    y_test = test_datadict['y_data']

    input_dim = len(col_list)
    output_dim = pred_horizon

    ###########################################
    # 多种子训练 + 平均
    ###########################################
    seed_preds = []
    for seed in train_seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        model = LstmModel(
            input_dim=input_dim,
            output_dim=output_dim,
            sequence_dim=seq_length,
            mid_dim=mid_dim,
            hidden_lstm_layers=hidden_layers,
            dropout_rate=dropout_rate,
            num_directions=1,
            MCDropout=None
        )
        model_train = LstmTrainNormalizedPeak(model)
        
        # 开启适用于归一化目标的峰值加权损失
        model_train.train(
            train_dataloader,
            val_datadict,
            num_epochs=num_epochs,
            lr=lr,
            early_stopping=early_stopping,
            verboose=0,
            loss_type='peak_aware' 
        )

        _, y_pred_seed = model_train.predict_xy(x_test, y_test)
        def show_range(name, value):
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            value = np.asarray(value)
            print(
                name,
                "min/median/max:",
                np.nanmin(value),
                np.nanmedian(value),
                np.nanmax(value)
            )
        
        print("rate_min, rate_max:", rate_min, rate_max)
        show_range("y_test（反归一化前）", y_test)
        show_range("y_pred（反归一化前）", y_pred_seed)
        if isinstance(y_pred_seed, torch.Tensor):
            y_pred_seed = y_pred_seed.detach().cpu().numpy()
        y_pred_seed = np.asarray(y_pred_seed, dtype=np.float64)
        if y_pred_seed.ndim != 2 or y_pred_seed.shape[1] != pred_horizon:
            raise ValueError(f'预测形状异常：{y_pred_seed.shape}')
        if not np.isfinite(y_pred_seed).all():
            raise ValueError(f'seed {seed} 预测包含非有限值。')
        seed_preds.append(y_pred_seed)
        print(f'  seed {seed} done, pred shape={y_pred_seed.shape}')

    # 多种子平均
    y_test_pred = np.mean(np.stack(seed_preds, axis=0), axis=0)

    if isinstance(y_test, torch.Tensor):
        y_test_np = y_test.detach().cpu().numpy()
    else:
        y_test_np = np.asarray(y_test)

    # 这里只反归一化，保留log尺度；最终保存前统一exp一次。
    y_test_pred = y_test_pred * (rate_max - rate_min) + rate_min
    y_test_np = y_test_np * (rate_max - rate_min) + rate_min

    ###########################################
    # 诊断打印
    ###########################################
    # 诊断时使用临时反变换值，不修改用于拼接输出的log值。
    pred_original = np.exp(y_test_pred) / RATE_DIVISOR
    true_original = np.exp(y_test_np) / RATE_DIVISOR
    horizon_mse = ((pred_original - true_original) ** 2).mean(axis=0)
    print('Horizon MSE (week_ahead=0..%d):' % (pred_horizon - 1),
          np.round(horizon_mse, 4))

    y0_true = true_original[:, 0]
    top_idx = np.argsort(y0_true)[-5:]
    print('Top-5 peaks (true vs pred):')
    for idx in top_idx:
        print(f'  true={y0_true[idx]:.2f}, pred={pred_original[idx, 0]:.2f}')

    ###########################################
    # 组织输出
    ###########################################
    re_test_pred = []
    for k in range(pred_horizon):
        tmp = pd.DataFrame(y_test_pred[:, k], columns=['point'])
        tmp['week_ahead'] = k
        re_test_pred.append(tmp)

    re_test_pred = pd.concat(re_test_pred, ignore_index=True)
    re_test = re_test.reset_index(drop=True)
    if len(re_test) != len(re_test_pred):
        raise ValueError(
            f'原始结果与预测长度不一致：{len(re_test)} vs {len(re_test_pred)}。'
            '请核对 DataTool.origin_re_output 的日期与步长排列。'
        )
    expected_horizons = re_test_pred['week_ahead'].to_numpy()
    if not np.array_equal(re_test['week_ahead'].to_numpy(), expected_horizons):
        raise ValueError('DataTool 输出步长排列与预测不一致，请核对 origin_re_output。')
    # 不使用反归一化标签覆盖 true；按目标日期直接匹配原始观测值。
    re_test['true'] = observed_true(re_test['date'])
    re_test = pd.concat([re_test, re_test_pred[['point']]], axis=1)
    
    return re_test


###############################################
# 4. Yearly rolling
###############################################
rolling_dates = [
    test_start_date + timedelta(days=52 * 7 * i)
    for i in range(20)
    if test_start_date + timedelta(days=52 * 7 * i)
    < (target_end_date - timedelta(days=(pred_horizon - 1) * 7))
]
rolling_dates.append(target_end_date - timedelta(days=(pred_horizon - 1) * 7))

re_test_total = pd.DataFrame()

for i in range(len(rolling_dates) - 1):
    test_start = rolling_dates[i]
    test_end = rolling_dates[i + 1] + timedelta(days=(pred_horizon - 1) * 7)

    print(f'Rolling {i}: test_start={test_start}, test_end={test_end}')

    re_test = one_rolling(df, test_start, test_end, pred_horizon)

    re_test = re_test.copy()
    re_test['date'] = pd.to_datetime(re_test['date'])
    date_origin = re_test['date'] - pd.to_timedelta(re_test['week_ahead'] * 7, unit='D')
    keep = (date_origin >= rolling_dates[i]) & (date_origin < rolling_dates[i + 1])
    re_test = re_test.loc[keep].reset_index(drop=True)

    if re_test.empty:
        raise ValueError(f'第 {i} 轮筛选后没有预测。')
    if re_test[['date', 'week_ahead']].isna().any().any():
        raise ValueError(f'第 {i} 轮存在缺失目标日期或预测步长。')

    re_test_total = pd.concat([re_test_total, re_test], ignore_index=True)

assert not re_test_total.duplicated(['date', 'week_ahead']).any()

###############################################
# 5. 后处理 & 保存
###############################################


re_test_total['point'] = np.exp(re_test_total['point']) / RATE_DIVISOR
# true 已是最终尺度，不能再次 exp；保存前再次按日期统一观测值。
re_test_total['true'] = observed_true(re_test_total['date'])
if not np.isfinite(re_test_total[['point', 'true']].to_numpy(dtype=float)).all():
    raise ValueError('最终输出包含非有限值，停止保存。')

re_test_total['point_avg'] = re_test_total['point']

dr.point_write(
    re=re_test_total,
    origin_path=pwd,
    mode=mode,
    model_name=model_name
)

print("Finished:", model_name)