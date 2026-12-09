import os
from datetime import timedelta

import numpy as np
import pandas as pd
from scipy.stats import norm


# ==================== 参数设置 ====================

model_list = [
    'baseline',
    'ARIMA_rolling',
    'GARCH_rolling',
    'RF_rolling',
    'XGB_rolling',
    'LGBM_rolling',
    'CB_rolling',
    'LSTM_direct_multioutput_rolling',
    'GRU_direct_multioutput_weighted_rolling',
    'MEAN',
    'AWAEshrink',
    'AWAEshrink0',
    'AWAEshrink25',
    'AWAEshrink50',
]

mode = 'test8_2023_add'

window_sizes = [
    5, 8, 10, 12, 14, 16, 18, 20,
    22, 24, 26, 28, 30, 32, 34,
    36, 38, 40, 42, 44, 46, 48, 50,
]

# 与原代码一致：当前工作目录的上一级为项目目录。
origin_path = os.path.abspath(os.path.dirname(os.getcwd()))
model_path = os.path.join(origin_path, 'Results', 'Point')
output_path = os.path.join(
    origin_path, 'Results', 'Interval_ydiff_raw'
)

os.makedirs(output_path, exist_ok=True)

# 保留原分位数列名和顺序。
quantile_col = [
    f'lower_{i}'
    for i in [2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
]
quantile_col.extend([
    f'upper_{i}'
    for i in [90, 80, 70, 60, 50, 40, 30, 20, 10, 5, 2]
])

quantile_probs = [
    0.01, 0.025, 0.05, 0.10, 0.15, 0.20,
    0.25, 0.30, 0.35, 0.40, 0.45,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
    0.85, 0.90, 0.95, 0.975, 0.99,
]


# ==================== 计算预测区间 ====================

for model_name in model_list:
    print('model =', model_name)

    input_file = os.path.join(
        model_path,
        f'forecast_{model_name}_{mode}.csv'
    )

    # 每个模型只读取一次点预测文件。
    df_input = pd.read_csv(input_file)
    df_input['date'] = pd.to_datetime(df_input['date'])

    if df_input['date'].isna().any():
        raise ValueError(f'{model_name}: date存在缺失值')

    if not df_input['week_ahead'].isin(range(9)).all():
        raise ValueError(f'{model_name}: week_ahead必须为0–8的整数')

    if df_input.duplicated(['date', 'week_ahead']).any():
        raise ValueError(
            f'{model_name}: 存在重复的date + week_ahead组合'
        )

    for window_size in window_sizes:
        df = df_input.copy()

        # 历史误差不足时，区间保留NaN。
        for ic in quantile_col:
            df[ic] = np.nan

        for wi in range(9):
            df_w = df.loc[df.week_ahead == wi, :].copy()

            if df_w.empty:
                continue

            # 同一步长的误差只计算一次。
            df_w['ydiff'] = (
                df_w['point'] - df_w['true']
            ).replace([np.inf, -np.inf], np.nan)

            date_list = list(df_w.date.unique())

            for di in date_list:
                di = pd.to_datetime(di)

                # di：目标周。
                # 发布周 = di - wi周。
                # 发布时真实值最多可用至发布前一周。
                cutoff = di - timedelta(weeks=int(wi) + 1)

                df_wd = df_w.loc[
                    (
                        df_w.date
                        > cutoff - timedelta(weeks=int(window_size))
                    )
                    & (df_w.date <= cutoff),
                    :
                ]

                errors = df_wd['ydiff'].dropna()

                if len(errors) < 2:
                    continue

                sd = errors.std()

                # 点预测直接取原始值，不作修改。
                point = df_w.loc[
                    df_w.date == di, 'point'
                ].values[0]

                if not np.isfinite(point) or not np.isfinite(sd):
                    continue

                if sd == 0:
                    interval_list = np.full(
                        len(quantile_probs), point, dtype=float
                    )
                else:
                    interval_list = norm.ppf(
                        q=quantile_probs,
                        loc=point,
                        scale=sd
                    )

                # 保留原来的赋值方式，负值截断为0。
                mask = (df.week_ahead == wi) & (df.date == di)

                for ic in range(len(quantile_col)):
                    df.loc[mask, quantile_col[ic]] = max(
                        interval_list[ic], 0.0
                    )

        output_file = os.path.join(
            output_path,
            f'interval{window_size}_{model_name}_{mode}.csv'
        )

        df.to_csv(output_file, index=False)

print('全部预测区间生成完成。')