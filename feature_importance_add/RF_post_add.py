"""
RF model train and predict
Feature importance using the current refit and tuning settings.
Use the full training set without an extra outer bootstrap.

"""

## import package
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import xgboost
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
from datetime import datetime,timedelta
from model.MLModel_bj import RFmodel, MLDataset
from tools.data import DataTool
from tools.plot import Plot_
############################################### preparation ##########################################
model_name = 'rf_rolling'
mode = 'test8_2023_add'
#test_start_date = '2005-11-01'
#test_end_date = None#'2016-06-30'

start_time = datetime.now()

#data路径
pwd=os.path.abspath(os.path.dirname(os.getcwd()))
origin_path=os.path.abspath(os.path.join(pwd, '..'))
path = pwd + '/Data/rolling_data_before1022_0121.parquet'

##预测变量
col_list = ['mean_temperature','rh',  "absenteeism","holiday",
            'rate', 'date_analysis']
dr = DataTool()
df_o = dr.data_output(path, col_list, mode = 'log')

#转换为时间格式
df_o['date_analysis'] = pd.to_datetime(df_o['date_analysis'])
#赋值数据集
df = copy.deepcopy(df_o)
df = df.loc[df.index >= pd.Timestamp('2022-9-1')].copy()
print("finally, start date = ", df.index.min())
# 筛选出最新日期的行，并删除 'date_analysis' 列
df_all = df.loc[df['date_analysis'] == max(df['date_analysis']),].drop('date_analysis', axis = 1)

############################################### fit and predict ##########################################
pred_stamp = 9
exp_mode = True
cov_list = ['mean_temperature','rh',"absenteeism","holiday"]

def prepare_train_data(df, test_start, pred_horizon):
    """使用本轮开始时可获得的快照，重新构造训练特征和缩放器。"""
    eligible = df.loc[df['date_analysis'] <= test_start, 'date_analysis']
    if eligible.empty:
        raise ValueError(f'{test_start}: 没有可用的训练快照。')
    train_analysis_end = eligible.max()
    # 即便快照包含未来日期，也不把预测起点及之后的结局放进训练集。
    df_train = df.loc[
        (df['date_analysis'] == train_analysis_end) & (df.index < test_start)
    ].drop(columns='date_analysis').sort_index().copy()
    if df_train.empty or df_train.index.has_duplicates:
        raise ValueError(f'{test_start}: 训练数据为空或周索引重复。')
    data_deal = MLDataset()
    train_datadict, _, _ = data_deal.get_train_data(
        df_train, max_rate_lag=14, cov_list=cov_list,
        max_cov_lag=14, pred_horizon=pred_horizon, validation=False
    )
    if len(train_datadict['x_data']) == 0:
        raise ValueError(f'{test_start}: 构造滞后后没有训练样本。')
    print('训练快照：', train_analysis_end,
          '；训练数据末周：', df_train.index.max(),
          '；训练样本数：', len(train_datadict['x_data']))
    return data_deal, train_datadict


def cv_param(df, random_state, test_start, pred_horizon):
    """每52周更新一次参数；其余轮次沿用参数并使用新增数据重新拟合。"""
    np.random.seed(random_state)
    random.seed(random_state)
    myrf = RFmodel()
    data_deal, train_datadict = prepare_train_data(df, test_start, pred_horizon)
    x_train, y_train = train_datadict['x_data'], train_datadict['y_data']
    # print(x_train.shape, y_train.shape)
    #随机森林模型的超参数网格#####改的更大点？？？？？？？？？
    params = {'n_estimators': [20,40,80,160,200,300],#随机森林中树的数量
          'max_depth': [2,4,8,16,32],#树的最大深度
          'random_state':[random_state]}#保证可重现性
    
    #交叉验证，5折
    myrf.CV_train_(x_train, y_train, fold_num = 5, param_dict = params)
    # myrf.fit_(x_train, y_train)

    return myrf, data_deal, train_datadict

def fit_and_predict(df, model, data_deal, train_datadict, pred_start, pred_end, pred_horizon, random_state):
    #设种子
    np.random.seed(random_state)
    random.seed(random_state)
    
    # 使用全部训练样本；不再额外做一次有放回抽样。
    x_train, y_train = train_datadict['x_data'].values, train_datadict['y_data'].values
    model.fit_(x_train, y_train, random_state)
    # 沿用 RF.py 的重要性提取和导出结构。
    # 特征顺序直接取本次训练的 x_data，与模型输入一致。
    model.feature_names = list(train_datadict['x_data'].columns)
    importance_array, feature_names = model.get_feature_importance()
    print("Feature names:", feature_names)
    importance_dfs = []
    for week_ahead in range(pred_horizon):
        importance_dfs.append(pd.DataFrame({
            'feature': feature_names,
            'importance': importance_array,
            'week_ahead': week_ahead
        }))
    all_importance_df = pd.concat(importance_dfs, ignore_index=True)
   
    # test data preparation
    max_lag = data_deal.output_max_lag()
    test_start_date = pred_start+timedelta(days=-int(7*max_lag))
    test_end_date = pred_end#+timedelta(days = (pred_horizon-1) * 7)
    # print("for generating predict data, start date = ",test_start_date,", end date = ",test_end_date )
    
    #预测区间
    df_test_o = df.loc[(df.index >= test_start_date) & (df.index <= test_end_date),:]
    # print("df_test_origin shape = ", df_test_o.shape, ", min date = ", df_test_o.index.min(),", max_date = ", df_test_o.index.max())
    df_test= data_deal.get_test_data(df_test_o)
    # print("for df_test, min = ", df_test.index.min(),", max = ",df_test.index.max())
    x_test, y_test = df_test.iloc[:,0:-pred_horizon].values, df_test.iloc[:,-pred_horizon:].values
    # print(x_test.shape, y_test.shape)
    # make prediction
    y_test_hat = model.predict_(x_test)
    #反归一化处理
    rate_max, rate_min = data_deal.output_rate_scaler()
    y_test, y_test_hat = y_test*(rate_max - rate_min)+rate_min , y_test_hat*(rate_max - rate_min)+rate_min 
    y_test, y_test_hat = np.exp(y_test), np.exp(y_test_hat)
    return y_test, y_test_hat, all_importance_df


# 预测起点和终点沿用原设置，区间仍然是左闭右开。
test_start_date = pd.to_datetime('2023-07-01')
last_target_date = pd.to_datetime('2026-06-22')
refit_every_weeks = 52
tune_every_weeks = 52
origin_stop = last_target_date - timedelta(weeks=pred_stamp - 1)
if origin_stop <= test_start_date:
    raise ValueError('预测区间为空，请检查起止日期。')

# 重训日期包含年度调参边界；不足4周的最后一段同样保留。
tuning_dates = list(pd.date_range(
    test_start_date, origin_stop, freq=f'{tune_every_weeks * 7}D',
    inclusive='left'
))
rolling_dates = sorted(set(
    list(pd.date_range(test_start_date, origin_stop,
                       freq=f'{refit_every_weeks * 7}D', inclusive='left'))
    + tuning_dates + [origin_stop]
))
re_test_total = pd.DataFrame()
mymodel = None
last_tuning_index = None
feature_importance_results = {}

for i_date in range(len(rolling_dates)-1):
    print("this prediction interval = ", rolling_dates[i_date], rolling_dates[i_date+1])
    test_start, test_end = rolling_dates[i_date], rolling_dates[i_date+1]+timedelta(days = (pred_stamp-1) * 7)
    #数据准备
    df_t = copy.deepcopy(df_all.loc[df_all.index<=pd.to_datetime(test_end),:])
    df_test = copy.deepcopy(df_t.loc[df_t.index >= test_start,:])
    #生成预测数据并调用模型函数
    re_test = dr.origin_re_output(df_test, left_len=0, pred_len = pred_stamp, exp_mode=exp_mode)
    print("----------------------------- i_date = ", i_date,", test_start = ", test_start, ', test_end = ',test_end)
    tuning_index = max(j for j, date in enumerate(tuning_dates) if date <= test_start)
    if mymodel is None or tuning_index != last_tuning_index:
        print('本轮更新超参数。')
        mymodel, data_deal, train_datadict = cv_param(
            df, random_state=tuning_index, test_start=test_start,
            pred_horizon=pred_stamp
        )
        last_tuning_index = tuning_index
    else:
        print('本轮沿用年度参数，使用最新训练数据重新拟合。')
        data_deal, train_datadict = prepare_train_data(df, test_start, pred_stamp)

    y_true, y_pred, importance_df = fit_and_predict(
        df_all, mymodel, data_deal, train_datadict,
        test_start, test_end, pred_stamp, random_state=tuning_index
    )
    importance_df['rolling_window'] = i_date
    importance_df['test_start'] = test_start
    importance_df['test_end'] = test_end
    importance_df['bootstrap'] = 0
    feature_importance_results[f'window_{i_date}_bst_0'] = importance_df

    re_test_pred = pd.concat([
        pd.DataFrame({'boot_0': y_pred[:, h]}) for h in range(pred_stamp)
    ], ignore_index=True)
    if len(re_test) != len(re_test_pred):
        raise ValueError('预测值数量与输出日期数量不一致，请检查数据处理函数。')
    re_test = pd.concat([
        re_test.reset_index(drop=True), re_test_pred
    ], axis=1)
    # 每个4周区间只保留本轮负责的预测起点：[test_start, next_start)。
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

    # 每轮只汇总一次；本变量已在循环之前初始化为空数据框。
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
# 只导出原 RF.py 中的一个重要性 CSV，文件名、列名及列顺序一致。
fi_path = pwd + f'/Results/FI_add/fi_{model_name}_{mode}.csv'
all_importance_dfs = pd.concat(feature_importance_results.values(), ignore_index=True)
all_importance_dfs.to_csv(fi_path, index=False)


end_time = datetime.now()
print("at the time<",start_time.strftime('%Y-%m-%d %H:%M:%S'),">, ",model_name,
      " begin,"," at the time<",end_time.strftime('%Y-%m-%d %H:%M:%S'),"> finished.") 
print("The running time totally =", (end_time-start_time).seconds," seconds.") 




