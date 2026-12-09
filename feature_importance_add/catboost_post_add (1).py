"""
catboost model train and predict
Yearly rolling

Changes vs. previous version:
- Removed the extra with-replacement bootstrap in fit_and_predict, which was
  averaging away peak weeks.
- Reduced the upper bound of l2_leaf_reg so peaks are shrunk less.
- Explicit Bernoulli subsampling instead of the default Bayesian bootstrap,
  which behaves more like bagging and preserves peak height.
"""

## import package
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import xgboost
import catboost as cb  # 导入catboost
warnings.filterwarnings('ignore')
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
from model.MLModel_bj import CatBoostModel, MLDataset
from tools.data import DataTool
from tools.plot import Plot_

############################################### preparation ##########################################
model_name = 'CB_rolling'
mode = 'test8_2023_add'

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
df = df.loc[df.index >= pd.Timestamp('2022-9-1')].copy()
print("finally, start date = ", df.index.min())
# 筛选出最新日期的行，并删除 'date_analysis' 列
df_all = df.loc[df['date_analysis'] == max(df['date_analysis']),].drop('date_analysis', axis=1)

############################################### fit and predict ##########################################
pred_stamp = 9
exp_mode = True
cov_list = ['mean_temperature', 'rh', "absenteeism", "holiday"]


def cv_param(df, random_state, test_start, pred_horizon):
    """
    first, update the parameter
    second, fit model and make prediction
    -----------------------------------------
    """
    # 设置种子
    np.random.seed(random_state)
    random.seed(random_state)

    # 找到训练数据的结束日期
    train_analysis_end = max([date_ for date_ in df.date_analysis.unique()
                              if date_ <= test_start])

    # 从 df 中选择出日期为 train_analysis_end 的行，作为训练集。并删除 date_analysis 列，因为它是日期数据，不是模型输入特征。
    df_train = copy.deepcopy(df.loc[df.date_analysis == train_analysis_end, :])
    df_train = df_train.drop('date_analysis', axis=1)

    mycat = CatBoostModel()
    data_deal = MLDataset()
    # 1. -------------------- get the best parameter ------------
    ### train data prepare
    train_datadict, _, feature_names = data_deal.get_train_data(df_train,
                                                 max_rate_lag=14,
                                                 cov_list=cov_list,
                                                 max_cov_lag=14,
                                                 pred_horizon=pred_horizon,
                                                 validation=False,
                                                 return_feature_names=True)
    x_train, y_train = train_datadict['x_data'], train_datadict['y_data']
    # CatBoost模型的超参数网格
    # l2_leaf_reg 上限从 7 降到 3，减少对峰值的 L2 收缩。
    # Bernoulli + subsample 替代默认 Bayesian bootstrap，保留峰值周的随机可见性。
    params = {
        'iterations': [100, 200, 300],          # 树的个数
        'depth': [3, 5, 7, 9],                  # 树的深度
        'learning_rate': [0.01, 0.05, 0.1, 0.2],  # 学习率
        'l2_leaf_reg': [1, 2, 3],               # L2正则化（上限降低）
        'bootstrap_type': ['Bernoulli'],        # 行采样方式
        'subsample': [0.8, 0.9],                # Bernoulli 下的行采样比例
        'random_seed': [random_state],          # 随机种子
        'verbose': [False],                     # 不输出训练信息
        'allow_writing_files': [False]          # 不写入文件
    }

    mycat.CV_train_(x_train, y_train, fold_num=5, param_dict=params)

    return mycat, data_deal, train_datadict


def fit_and_predict(df, model, data_deal, train_datadict, pred_start, pred_end, pred_horizon, random_state):
    # 设种子
    np.random.seed(random_state)
    random.seed(random_state)

    # 使用全部训练样本；不再额外做一次有放回抽样。
    x_train, y_train = train_datadict['x_data'].values, train_datadict['y_data'].values
    model.fit_(x_train, y_train, random_state)
    # 沿用原 catboost 文件的重要性计算方式，名称顺序与训练输入一致。
    model.feature_names = list(train_datadict['x_data'].columns)
    importance_array, feature_names = model.get_feature_importance()
    print("Feature importance calculated for CatBoost model")
    importance_dfs = []
    for week_ahead in range(pred_horizon):
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance_array,
            'week_ahead': week_ahead
        })
        importance_dfs.append(importance_df)
    all_importance_df = pd.concat(importance_dfs, ignore_index=True)

    # test data preparation
    max_lag = data_deal.output_max_lag()
    test_start_date = pred_start + timedelta(days=-int(7 * max_lag))
    test_end_date = pred_end  # +timedelta(days = (pred_horizon-1) * 7)

    # 预测区间
    df_test_o = df.loc[(df.index >= test_start_date) & (df.index <= test_end_date), :]
    df_test = data_deal.get_test_data(df_test_o)
    x_test, y_test = df_test.iloc[:, 0:-pred_horizon].values, df_test.iloc[:, -pred_horizon:].values
    # make prediction
    y_test_hat = model.predict_(x_test)
    # 反归一化处理
    rate_max, rate_min = data_deal.output_rate_scaler()
    y_test, y_test_hat = y_test * (rate_max - rate_min) + rate_min, y_test_hat * (rate_max - rate_min) + rate_min
    y_test, y_test_hat = np.exp(y_test), np.exp(y_test_hat)

    # ---- per-horizon diagnosis ----
    horizon_mse = ((y_test_hat - y_test) ** 2).mean(axis=0)
    print('Horizon MSE (week_ahead=0..%d):' % (pred_horizon - 1),
          np.round(horizon_mse, 4))
    return y_test, y_test_hat, all_importance_df


# 生成滚动日期
test_start_date = pd.to_datetime('2023-07-01')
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
for i_date in range(len(rolling_dates) - 1):
    print("this prediction interval = ", rolling_dates[i_date], rolling_dates[i_date + 1])
    test_start, test_end = rolling_dates[i_date], rolling_dates[i_date + 1] + timedelta(days=(pred_stamp - 1) * 7)
    # 数据准备
    df_t = copy.deepcopy(df_all.loc[df_all.index <= pd.to_datetime(test_end), :])
    df_test = copy.deepcopy(df_t.loc[df_t.index >= test_start, :])
    # 生成预测数据并调用模型函数
    re_test = dr.origin_re_output(df_test, left_len=0, pred_len=pred_stamp, exp_mode=exp_mode)
    print("----------------------------- i_date = ", i_date, ", test_start = ", test_start, ', test_end = ', test_end)
    # 使用交叉验证和参数调整
    mymodel, data_deal, train_datadict = cv_param(df, random_state=i_date, test_start=test_start, pred_horizon=pred_stamp)
    # 单次点预测；不再进行外部 bootstrap 重采样
    for bst in range(bootstrap_times):
        print("-------------------------- bootstrap = ", bst, " ----------------------------------")
        y_true, y_pred, importance_df = fit_and_predict(df_all, mymodel, data_deal, train_datadict, test_start, test_end, pred_stamp, random_state=i_date)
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
        re_test = pd.concat([re_test, re_test_pred[[f'boot_{bst}']]], axis=1)
        # 汇总所有的测试结果
    # 每个年度只保留本轮负责的预测起点：[test_start, next_start)。
    # test_end 为构建多步标签而延伸，不代表这些起点都应保留。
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
# 与原 catboost 文件相同：导出重要性 CSV，并保留预测结果导出。
fi_path = pwd + f'/Results/FI_add/fi_{model_name}_{mode}.csv'
all_importance_dfs = pd.concat(feature_importance_results.values(), ignore_index=True)
all_importance_dfs.to_csv(fi_path, index=False)

re_test_total.rename(columns={'boot_0': 'point'}, inplace=True)
# 转换
re_test_total['point'] = np.exp(re_test_total['point']) / 10
re_test_total['true'] = np.exp(re_test_total['true']) / 10

re_test_total['point_avg'] = re_test_total['point']

dr.point_write(re=re_test_total, origin_path=pwd, mode=mode, model_name=model_name)

end_time = datetime.now()
print("at the time<", start_time.strftime('%Y-%m-%d %H:%M:%S'), ">, ", model_name,
      " begin,", " at the time<", end_time.strftime('%Y-%m-%d %H:%M:%S'), "> finished.")
print("The running time totally =", (end_time - start_time).seconds, " seconds.")