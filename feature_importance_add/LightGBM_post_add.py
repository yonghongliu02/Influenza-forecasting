"""
LightGBM direct 0-8-week forecasts with annual refitting
Yearly rolling

Horizon-segmented LightGBM:
- Near horizons 0..SPLIT_HORIZON-1 use loose regularisation to preserve peaks.
- Far horizons SPLIT_HORIZON..pred_horizon-1 use tight regularisation to
  control variance on the hardest horizons.
- Hyperparameters are tuned once every 52 weeks (aligned with RF).
  Within a tuning year the selected parameters are reused and the model is
  only refit on the latest training snapshot.
- Per-horizon MSE is printed each round for diagnosis.
"""

## import package
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import copy
import os
import sys
# 获取当前工作目录
current_dir = os.getcwd()
# 获取上一层目录
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from datetime import datetime, timedelta
from model.MLModel_bj import MLDataset
from lightgbm import LGBMRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from tools.data import DataTool
from tools.plot import Plot_

############################################### preparation ##########################################
model_name = 'LGBM_rolling'
mode = 'test8_2023_add'  # save separately from existing forecasts

start_time = datetime.now()

# data路径
pwd = os.path.abspath(os.path.dirname(os.getcwd()))
origin_path = os.path.abspath(os.path.join(pwd, '..'))
path = pwd + '/Data/rolling_data_before1022_0121.parquet'

## 预测变量
col_list = ['mean_temperature', 'rh', "absenteeism", "holiday",
            'rate', 'date_analysis']
dr = DataTool()
df_o = dr.data_output(path, col_list, mode='log')

# 转换为时间格式
df_o['date_analysis'] = pd.to_datetime(df_o['date_analysis'])
# 赋值数据集
df = copy.deepcopy(df_o)
df.index = pd.to_datetime(df.index)
# 保留原始训练起始日期。
df = df.loc[df.index >= pd.Timestamp('2022-9-1')].copy()
missing_columns = set(col_list) - set(df.columns)
if missing_columns:
    raise ValueError(f'DataTool did not return requested columns: {missing_columns}')
# Select exactly the declared columns; ensure rate remains the last numeric column.
df = df.loc[:, col_list].copy()
print("finally, start date = ", df.index.min())
# Latest snapshot supplies evaluation truth and test features, as in the source.
df_all = df.loc[df['date_analysis'] == max(df['date_analysis']),].drop('date_analysis', axis=1)

############################################### fit and predict ##########################################
pred_stamp = 9
exp_mode = True
cov_list = ['mean_temperature', 'rh', "absenteeism", "holiday"]
SPLIT_HORIZON = 6  # 0..3 near (loose), 4..8 far (tight)


class _LGBMSegmentModel:
    """Two MultiOutputRegressors: loose regularisation for near horizons,
    tight regularisation for far horizons."""

    def __init__(self, random_state, pred_horizon, split_horizon=SPLIT_HORIZON):
        self.random_state = random_state
        self.pred_horizon = pred_horizon
        self.split_horizon = split_horizon
        self.near = None   # MultiOutputRegressor for 0..split_horizon-1
        self.far = None    # MultiOutputRegressor for split_horizon..pred_horizon-1

    def _near_space(self):
        # Loose regularisation: keep capacity and weak L2 so peaks survive.
        params = []
        for depth, leaves in [(2, 4), (3, 7), (4, 15), (5, 15), (5, 31)]:
            params.append({
                'estimator__max_depth': [depth],
                'estimator__num_leaves': [leaves],
                'estimator__min_child_samples': [3, 5],
                'estimator__learning_rate': [0.03, 0.05],
                'estimator__n_estimators': [150, 300],
                'estimator__subsample': [0.7, 0.8, 0.9],
                'estimator__subsample_freq': [1],
                'estimator__colsample_bytree': [0.7, 0.8, 0.9],
                'estimator__reg_alpha': [0.0, 0.1],
                'estimator__reg_lambda': [1.0],
            })
        return params

    def _far_space(self):
        # Tight regularisation: smaller trees, larger leaves, stronger L2.
        params = []
        for depth, leaves in [(2, 4), (3, 7), (4, 10), (4, 15), (5, 15)]:
            params.append({
                'estimator__max_depth': [depth],
                'estimator__num_leaves': [leaves],
                'estimator__min_child_samples': [10, 20],
                'estimator__learning_rate': [0.03, 0.05],
                'estimator__n_estimators': [100, 150, 200],
                'estimator__subsample': [0.7, 0.8, 0.9],
                'estimator__subsample_freq': [1],
                'estimator__colsample_bytree': [0.7, 0.8, 0.9],
                'estimator__reg_alpha': [0.0, 0.1],
                'estimator__reg_lambda': [5.0, 10.0],
            })
        return params

    def _search(self, x_train, y_train, params, n_iter, tag):
        gap = self.pred_horizon - 1
        val_weeks = min(13, (len(x_train) - gap - 20) // 3)
        if val_weeks < 4:
            raise ValueError('Too few training weeks for temporal parameter selection')
        splits = list(TimeSeriesSplit(
            n_splits=3, test_size=val_weeks, gap=gap
        ).split(x_train))
        base = LGBMRegressor(
            objective='regression', random_state=self.random_state,
            n_jobs=1, verbosity=-1, subsample_freq=1,
            importance_type='gain', deterministic=True, force_col_wise=True
        )
        search = RandomizedSearchCV(
            MultiOutputRegressor(base, n_jobs=1),
            param_distributions=params, n_iter=n_iter,
            scoring='neg_mean_squared_error', cv=splits,
            random_state=self.random_state, n_jobs=3,
            refit=True, error_score='raise'
        )
        search.fit(x_train, y_train)
        print(f'[{tag}] best params:', search.best_params_)
        print(f'[{tag}] temporal CV MSE:', -search.best_score_)
        return search.best_estimator_

    def tune(self, x_train, y_train):
        y_near = y_train[:, :self.split_horizon]
        y_far = y_train[:, self.split_horizon:]
        self.near = self._search(
            x_train, y_near, self._near_space(), n_iter=40, tag='near'
        )
        if y_far.shape[1] > 0:
            self.far = self._search(
                x_train, y_far, self._far_space(), n_iter=40, tag='far'
            )

    def refit(self, x_train, y_train):
        # Reuse tuned parameters; only refit on the latest snapshot.
        y_near = y_train[:, :self.split_horizon]
        self.near.fit(x_train, y_near)
        if self.far is not None:
            y_far = y_train[:, self.split_horizon:]
            self.far.fit(x_train, y_far)

    def predict_(self, x_test):
        parts = [self.near.predict(x_test)]
        if self.far is not None:
            parts.append(self.far.predict(x_test))
        return np.concatenate(parts, axis=1)


def _prepare_training_snapshot(df, test_start, pred_horizon):
    """Build the training snapshot and lagged features for one refit round."""
    train_analysis_end = max([date_ for date_ in df.date_analysis.unique()
                              if date_ <= test_start])
    df_train = copy.deepcopy(df.loc[df.date_analysis == train_analysis_end, :])
    df_train = df_train.drop('date_analysis', axis=1)
    df_train = df_train.loc[df_train.index < test_start].sort_index()
    # Do not silently delete historical weeks. Complete missing covariates
    # using your chosen past-only preprocessing before running this script.
    if not np.isfinite(df_train.to_numpy(dtype=float)).all():
        raise ValueError('Training NA or infinity: inspect preprocessing; historical rows were not removed')
    if (df_train.index.has_duplicates or
            not df_train.index.to_series().diff().dropna().eq(pd.Timedelta(weeks=1)).all()):
        raise ValueError('Training weeks must be continuous and unique')

    data_deal = MLDataset()
    train_datadict, _, _ = data_deal.get_train_data(
        df_train, max_rate_lag=14, cov_list=cov_list,
        max_cov_lag=14, pred_horizon=pred_horizon, validation=False
    )
    x_train, y_train = train_datadict['x_data'], train_datadict['y_data']
    if not x_train.index.is_monotonic_increasing or x_train.empty:
        raise ValueError('Training features must be nonempty and chronological')
    if not (np.isfinite(x_train.to_numpy()).all() and
            np.isfinite(y_train.to_numpy()).all()):
        raise ValueError('Nonfinite inputs after MLDataset processing; inspect scaling')
    abs_cols = [c for c in x_train.columns if 'absenteeism' in str(c)]
    print('Mode:', mode, '; samples/features:', x_train.shape)
    print('Feature training period:', x_train.index.min(), x_train.index.max())
    print('Absenteeism features:', abs_cols)
    if 'absenteeism' in cov_list and not abs_cols:
        raise ValueError('Absenteeism requested but absent from final features')

    return df_train, data_deal, train_datadict, x_train, y_train, abs_cols


def tune_param(df, random_state, test_start, pred_horizon):
    """Tune hyperparameters once per tuning year and refit on the snapshot."""
    np.random.seed(random_state)
    random.seed(random_state)

    (df_train, data_deal, train_datadict,
     x_train, y_train, abs_cols) = _prepare_training_snapshot(
        df, test_start, pred_horizon)

    model = _LGBMSegmentModel(random_state, pred_horizon)
    model.tune(x_train.to_numpy(), y_train.to_numpy())

    # Per-segment feature importance: verify absenteeism helps each segment.
    for tag, est in [('near', model.near), ('far', model.far)]:
        if est is None:
            continue
        gains = np.stack([m.feature_importances_ for m in est.estimators_])
        gains = gains / np.maximum(gains.sum(axis=1, keepdims=True), 1e-15)
        importance = pd.Series(gains.mean(axis=0), index=x_train.columns)
        print(f'[{tag}] top importances:',
              importance.nlargest(10).to_dict())
        if abs_cols:
            print(f'[{tag}] absenteeism total importance:',
                  importance.loc[abs_cols].sum())

    return model, data_deal, train_datadict


def refit_only(df, model, test_start, pred_horizon):
    """Reuse the tuned parameters and refit on the latest training snapshot."""
    (_, data_deal, train_datadict,
     x_train, y_train, _) = _prepare_training_snapshot(
        df, test_start, pred_horizon)
    model.refit(x_train.to_numpy(), y_train.to_numpy())
    return data_deal, train_datadict


def get_feature_importance_df(model, feature_names):
    """提取新版分段模型各步长的归一化 gain，沿用原重要性表的列格式。"""
    importance_dfs = []
    for offset, segment in [(0, model.near), (model.split_horizon, model.far)]:
        if segment is None:
            continue
        for j, estimator in enumerate(segment.estimators_):
            gains = np.asarray(estimator.feature_importances_, dtype=float)
            if gains.ndim != 1 or len(gains) != len(feature_names):
                raise ValueError('Feature importance and training column counts differ')
            # 与新版 tune_param 中的 gain 归一化口径一致。
            importance_array = gains / max(gains.sum(), 1e-15)
            importance_dfs.append(pd.DataFrame({
                'feature': feature_names,
                'importance': importance_array,
                'week_ahead': offset + j
            }))
    if len(importance_dfs) != model.pred_horizon:
        raise ValueError('Feature importance does not cover all forecast horizons')
    return pd.concat(importance_dfs, ignore_index=True)


def fit_and_predict(df, model, data_deal, train_datadict, pred_start, pred_end, pred_horizon, random_state):
    # 设种子
    np.random.seed(random_state)
    random.seed(random_state)

    # Search / refit already fitted the selected regressors on all training rows.
    # No one-off external bootstrap, which would omit historical observations.

    # test data preparation
    max_lag = data_deal.output_max_lag()
    test_start_date = pred_start + timedelta(days=-int(7 * max_lag))
    test_end_date = pred_end  # +timedelta(days = (pred_horizon-1) * 7)

    # 预测区间
    df_test_o = df.loc[(df.index >= test_start_date) & (df.index <= test_end_date), :]
    df_test = data_deal.get_test_data(df_test_o)
    x_test, y_test = df_test.iloc[:, 0:-pred_horizon].values, df_test.iloc[:, -pred_horizon:].values
    expected = train_datadict['x_data'].columns.tolist()
    if df_test.columns[:-pred_horizon].tolist() != expected:
        raise ValueError('Training and prediction feature columns do not match')
    if not np.isfinite(x_test).all():
        raise ValueError('Nonfinite test features')
    # make prediction
    y_test_hat = model.predict_(x_test)
    # 反归一化处理
    rate_max, rate_min = data_deal.output_rate_scaler()
    y_test, y_test_hat = y_test * (rate_max - rate_min) + rate_min, y_test_hat * (rate_max - rate_min) + rate_min
    # 按用户要求保留原始反变换处理。
    y_test, y_test_hat = np.exp(y_test), np.exp(y_test_hat)

    # ---- per-horizon diagnosis ----
    horizon_mse = ((y_test_hat - y_test) ** 2).mean(axis=0)
    print('Horizon MSE (week_ahead=0..%d):' % (pred_horizon - 1),
          np.round(horizon_mse, 4))
    all_importance_df = get_feature_importance_df(
        model, train_datadict['x_data'].columns.tolist()
    )
    return y_test, y_test_hat, all_importance_df


# 生成滚动日期
test_start_date = pd.to_datetime('2023-12-01')
max_year_range = 15
year_step = 1
rolling_dates = [test_start_date +
                 timedelta(days=52 * 7 * i)
                 for i in range(0, max_year_range, year_step)
                 if test_start_date + timedelta(days=52 * 7 * i) < (pd.to_datetime('2026-06-22') - timedelta(days=(pred_stamp - 1) * 7))]

# 添加最终的滚动日期
rolling_dates.append(pd.to_datetime('2026-06-22') - timedelta(days=(pred_stamp - 1) * 7))
# 准备测试数据
df_test_total = copy.deepcopy(df.loc[df.index >= test_start_date, :])
# 空数据框
re_test_total = pd.DataFrame()
feature_importance_results = {}

bootstrap_times = 1
tune_every_weeks = 52
last_tune_index = None
mymodel = None

for i_date in range(len(rolling_dates) - 1):
    print("this prediction interval = ", rolling_dates[i_date], rolling_dates[i_date + 1])
    test_start, test_end = rolling_dates[i_date], rolling_dates[i_date + 1] + timedelta(days=(pred_stamp - 1) * 7)
    # 数据准备
    df_t = copy.deepcopy(df_all.loc[df_all.index <= pd.to_datetime(test_end), :])
    df_test = copy.deepcopy(df_t.loc[df_t.index >= test_start, :])
    # 生成预测数据并调用模型函数
    re_test = dr.origin_re_output(df_test, left_len=0, pred_len=pred_stamp, exp_mode=exp_mode)
    print("----------------------------- i_date = ", i_date, ", test_start = ", test_start, ', test_end = ', test_end)

    # 年度调参边界：与 RF 的 tune_every_weeks 对齐。
    tune_index = int((test_start - pd.Timestamp('2023-12-01')).days // (tune_every_weeks * 7))
    if mymodel is None or tune_index != last_tune_index:
        print('本轮更新超参数。')
        mymodel, data_deal, train_datadict = tune_param(
            df, random_state=tune_index, test_start=test_start,
            pred_horizon=pred_stamp
        )
        last_tune_index = tune_index
    else:
        print('本轮沿用年度参数，使用最新训练数据重新拟合。')
        data_deal, train_datadict = refit_only(
            df, mymodel, test_start, pred_stamp
        )

    # 单次点预测；不再进行外部 bootstrap 重采样
    for bst in range(bootstrap_times):
        print("-------------------------- bootstrap = ", bst, " ----------------------------------")
        y_true, y_pred, importance_df = fit_and_predict(
            df_all, mymodel, data_deal, train_datadict,
            test_start, test_end, pred_stamp, random_state=tune_index
        )
        importance_df['rolling_window'] = i_date
        importance_df['test_start'] = test_start
        importance_df['test_end'] = test_end
        importance_df['bootstrap'] = bst
        feature_importance_results[f'window_{i_date}_bst_{bst}'] = importance_df

        re_test_pred = pd.DataFrame()
        for i in range(pred_stamp):
            re_t = pd.DataFrame(y_pred[:, i], columns=[f'boot_{bst}'])
            re_t['week_ahead'] = i
            re_test_pred = pd.concat([re_test_pred, re_t], ignore_index=True)
        if len(re_test) != len(re_test_pred):
            raise ValueError('Prediction/truth row counts differ; inspect DataTool date alignment')
        re_test = re_test.reset_index(drop=True)
        re_test = pd.concat([re_test, re_test_pred[[f'boot_{bst}']]], axis=1)

    # 每个年度只保留本轮负责的预测起点：[test_start, next_start)。
    re_test = re_test.copy()
    re_test['date'] = pd.to_datetime(re_test['date'])
    date_origin = (
        re_test['date']
        - pd.to_timedelta(re_test['week_ahead'] * 7, unit='D')
    )
    keep = (
        (date_origin >= rolling_dates[i_date]) &
        (date_origin < rolling_dates[i_date + 1])
    )
    re_test = re_test.loc[keep].reset_index(drop=True)

    if re_test.empty:
        raise ValueError(f'第 {i_date} 轮筛选后没有预测，请检查日期与数据处理函数。')
    if re_test[['date', 'week_ahead']].isna().any().any():
        raise ValueError(f'第 {i_date} 轮存在缺失目标日期或预测步长。')

    dup_current = re_test.duplicated(['date', 'week_ahead'], keep=False)
    if dup_current.any():
        print(re_test.loc[dup_current].head(30))
        raise ValueError(f'第 {i_date} 轮内部存在重复，请检查单轮数据生成函数。')

    # 每轮只汇总一次；本变量已在年度循环之前初始化为空数据框。
    re_test_total = pd.concat([re_test_total, re_test], ignore_index=True)
    dup_total = re_test_total.duplicated(['date', 'week_ahead'], keep=False)
    if dup_total.any():
        print(re_test_total.loc[dup_total].head(30))
        raise ValueError(f'第 {i_date} 轮汇总后存在重复，请检查是否重复运行或拼接。')

    kept_origins = (
        re_test['date']
        - pd.to_timedelta(re_test['week_ahead'] * 7, unit='D')
    )
    print('本轮保留的预测起点：', kept_origins.min(), '至', kept_origins.max())
    print('本轮记录数：', len(re_test), '；累计重复记录数：0')

# 保存前再次检查唯一性；不会通过直接去重来隐藏不同预测值。
assert not re_test_total.duplicated(['date', 'week_ahead']).any()

############################################### save ##########################################
# 按原 LightGBM 文件的命名、列名和列顺序导出重要性。
fi_path = pwd + f'/Results/FI_add/fi_{model_name}_{mode}.csv'
all_importance_dfs = pd.concat(feature_importance_results.values(), ignore_index=True)
all_importance_dfs.to_csv(fi_path, index=False)

re_test_total.rename(columns={'boot_0': 'point'}, inplace=True)
# 按用户要求保留原始保存前转换。
re_test_total['point'] = np.exp(re_test_total['point']) / 10
re_test_total['true'] = np.exp(re_test_total['true']) / 10

if not np.isfinite(re_test_total['point'].to_numpy()).all():
    raise ValueError('Nonfinite final predictions; output was not saved')
re_test_total['point_avg'] = re_test_total['point']

dr.point_write(re=re_test_total, origin_path=pwd, mode=mode, model_name=model_name)

end_time = datetime.now()
print("at the time<", start_time.strftime('%Y-%m-%d %H:%M:%S'), ">, ", model_name,
      " begin,", " at the time<", end_time.strftime('%Y-%m-%d %H:%M:%S'), "> finished.")
print("The running time totally =", (end_time - start_time).seconds, " seconds.")