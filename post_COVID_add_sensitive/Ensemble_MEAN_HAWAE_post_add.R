# 实时自适应集成：MEAN、AWAE、HAWAE；不进行任何峰值筛选。
# 输入CSV必须已在统一最终尺度；本脚本不执行log/exp或比例转换。
# date_origin = date - 7*week_ahead。
# 可用真实值截止日 = date_origin - 7*report_delay_weeks。
# 各步长独立计算近期指数衰减RMSE，权重与RMSE成反比。
# HAWAE权重 = equal_share/M + (1-equal_share)*AWAE权重。
# 误差历史少于2个目标周或任一模型缺有效RMSE时回退等权。
# 历史误差从rolling_start_date开始积累，与原来的冷启动设置一致。
# 读取的true应代表该截止日实际可获得的数据；最终修订值不能还原历史数据版本。

# 加载必要的库
library(dplyr)
library(lubridate)
library(readr)
library(purrr)

# 不隐藏警告，便于检查输入数据。

AVG_ENSEMBLE <- function(model_list, forecasting_mode, origin_path, rolling_start_date,
                         report_delay_weeks = 1L) {
  stopifnot(
    length(report_delay_weeks) == 1L, is.finite(report_delay_weeks),
    report_delay_weeks >= 0, report_delay_weeks == as.integer(report_delay_weeks),
    length(model_list) >= 2L, !anyNA(model_list), !anyDuplicated(model_list)
  )
  self <- list()
  self$model_list <- model_list
  self$forecasting_mode <- forecasting_mode
  
  self$max_pred_horizon <- 8
  self$report_delay_weeks <- report_delay_weeks
  self$target_start_date <- as.Date("2024-07-01")
  self$target_end_date <- as.Date("2026-06-22")
  
  self$rolling_start_date <- rolling_start_date
  self$origin_path <- origin_path
  self$model_path <- paste0(self$origin_path, '/Results/Point/')
  
  # 1. 预测原点 = 目标日 - 步长周
  self$get_origin_date <- function(df) {
    as.Date(df$date) - weeks(df$week_ahead)
  }
  
  self$load_inputs <- function() {
    template_cols <- NULL
    df_test <- purrr::map_dfr(self$model_list, function(m) {
      path_mt <- paste0(self$model_path, 'forecast_', m, '_',
                        self$forecasting_mode, '.csv')
      if (!file.exists(path_mt)) stop("找不到文件：", path_mt)
      df_mt_o <- read_csv(path_mt, show_col_types = FALSE)
      required <- c("date", "week_ahead", "true", "point_avg")
      if (!all(required %in% names(df_mt_o))) {
        stop(m, " 缺少字段：", paste(setdiff(required, names(df_mt_o)), collapse = ", "))
      }
      if (is.null(template_cols)) template_cols <<- names(df_mt_o)
      df_mt_o$date <- as.Date(df_mt_o$date)
      if (anyNA(df_mt_o$date) || anyNA(df_mt_o$week_ahead) ||
          any(!is.finite(df_mt_o$week_ahead)) ||
          any(df_mt_o$week_ahead != floor(df_mt_o$week_ahead))) {
        stop(m, " 存在无效日期或预测步长。")
      }
      df_mt_o <- df_mt_o %>%
        dplyr::filter(date > self$rolling_start_date,
                      date <= self$target_end_date)
      if (anyDuplicated(df_mt_o[c("date", "week_ahead")])) {
        stop(m, " 的 date + week_ahead 存在重复，请先检查单模型文件。")
      }
      df_mt_o$model <- m
      df_mt_o
    })
    # 统一真实值：检查所有模型、所有步长的同一目标周真实值一致。
    truth_check <- df_test %>%
      dplyr::filter(is.finite(true)) %>%
      dplyr::group_by(date) %>%
      dplyr::summarise(lo = min(true), hi = max(true), .groups = "drop")
    if (any(truth_check$hi - truth_check$lo >
            1e-8 * pmax(1, abs(truth_check$lo), abs(truth_check$hi)))) {
      stop("单模型文件的真实值不一致，请先统一评价结局。")
    }
    # 仅补齐已在输入中存在的真实值；选模时仍按可用日期截断。
    df_test <- df_test %>%
      dplyr::select(-true) %>%
      dplyr::left_join(truth_check %>% dplyr::select(date, true = lo), by = "date")
    df_test$date_origin <- self$get_origin_date(df_test)
    list(df = df_test, template_cols = template_cols)
  }
  
  combine_all <- function(model_name, lambda_ = 0, equal_share = 1,
                          history_weeks = 6L) {
    stopifnot(length(equal_share) == 1L, is.finite(equal_share),
              equal_share >= 0, equal_share <= 1,
              length(lambda_) == 1L, is.finite(lambda_), lambda_ >= 0,
              length(history_weeks) == 1L, is.finite(history_weeks),
              history_weeks >= 2, history_weeks == floor(history_weeks))
    model_list <- self$model_list
    mode <- self$forecasting_mode
    model_path <- self$model_path
    rolling_start_date <- self$rolling_start_date
    target_start_date <- self$target_start_date
    target_end_date <- self$target_end_date
    pred_horizons <- 0:self$max_pred_horizon
    
    # 读入并检查
    inputs <- lapply(model_list, function(m) {
      filename <- file.path(model_path, paste0('forecast_', m, '_', mode, '.csv'))
      if (!file.exists(filename)) stop('找不到文件：', filename)
      x <- read_csv(filename, show_col_types = FALSE)
      required <- c('date', 'week_ahead', 'true', 'point_avg')
      if (!all(required %in% names(x))) {
        stop(m, ' 缺少字段：', paste(setdiff(required, names(x)), collapse = ', '))
      }
      x <- x %>%
        dplyr::transmute(date = as.Date(date), week_ahead = week_ahead,
                  true = true, point_avg = point_avg, model = m)
      if (anyNA(x$date) || anyNA(x$week_ahead) ||
          any(!is.finite(x$week_ahead)) ||
          any(x$week_ahead != floor(x$week_ahead))) {
        stop(m, ' 存在无效日期或预测步长。')
      }
      x <- x %>%
        dplyr::mutate(date_origin = date - 7L * week_ahead) %>%
        dplyr::filter(date >= rolling_start_date,
                      date >= target_start_date, date <= target_end_date,
                      date_origin >= rolling_start_date,
                      week_ahead %in% pred_horizons)
      if (anyDuplicated(x[c('date', 'week_ahead')])) {
        stop(m, ' 的 date + week_ahead 存在重复，请先检查单模型文件。')
      }
      x
    })
    df_full <- dplyr::bind_rows(inputs)
    if (nrow(df_full) == 0L) stop('日期范围内没有输入预测，请检查设置。')
    
    # 同一目标周真实值应一致
    truth_check <- df_full %>%
      dplyr::filter(is.finite(true)) %>%
      dplyr::group_by(date) %>%
      dplyr::summarise(lo = min(true), hi = max(true), .groups = 'drop')
    if (any(!isTRUE(all.equal(truth_check$lo, truth_check$hi,
                              tolerance = 1e-8)))) {
      stop('单模型文件的真实值不一致，请先统一评价结局。')
    }
    
    keys <- c("date_origin", "date", "week_ahead")
    df_full$forecast_present <- TRUE
    candidates <- df_full
    audit <- candidates %>%
      dplyr::group_by(date_origin, date, week_ahead) %>%
      dplyr::summarise(
        n_models = sum(!is.na(forecast_present)),
        n_valid = sum(is.finite(point_avg)),
        expected_models = length(model_list),
        .groups = 'drop'
      ) %>%
      dplyr::mutate(included = expected_models > 0L & n_valid == expected_models)
    eligible <- audit %>% dplyr::filter(included) %>% dplyr::select(dplyr::all_of(keys))

    forecasts <- candidates %>%
      dplyr::inner_join(eligible, by = keys)

    if (equal_share < 1 && nrow(forecasts) > 0L) {
      # 只使用模型池齐备的历史组合，确保各模型在相同目标周比较。
      history <- forecasts %>%
        dplyr::filter(is.finite(point_avg)) %>%
        dplyr::inner_join(
          truth_check %>% dplyr::select(date, observed = lo), by = 'date'
        )
      weights <- forecasts %>%
        dplyr::group_by(date_origin, date, week_ahead) %>%
        dplyr::group_modify(function(current, key) {
          issue_date <- key$date_origin
          cutoff <- issue_date - 7 * self$report_delay_weeks
          recent <- history %>%
            dplyr::filter(week_ahead == key$week_ahead,
                          date_origin < issue_date, date <= cutoff,
                          date > cutoff - 7 * history_weeks)
          scores <- recent %>%
            dplyr::mutate(decay = exp(-lambda_ * (as.numeric(cutoff - date) / 7))) %>%
            dplyr::group_by(model) %>%
            dplyr::summarise(
              rmse = sqrt(weighted.mean((observed - point_avg)^2, decay)),
              .groups = 'drop')
          n_history <- dplyr::n_distinct(recent$date)
          result <- current %>%
            dplyr::select(model) %>%
            dplyr::left_join(scores, by = 'model')
          use_rmse <- n_history >= 2L && all(is.finite(result$rmse))
          if (use_rmse) {
            safe_rmse <- pmax(result$rmse, 1e-12)
            inverse_rmse <- min(safe_rmse) / safe_rmse
            result$model_weight <- equal_share / nrow(current) +
              (1 - equal_share) * inverse_rmse / sum(inverse_rmse)
          } else {
            result$model_weight <- 1 / nrow(current)
          }
          result %>% dplyr::mutate(
            latest_available_date = cutoff,
            latest_used_date = if (n_history > 0L) max(recent$date) else as.Date(NA_character_),
            n_history = n_history,
            used_equal_fallback = !use_rmse
          )
        }) %>%
        dplyr::ungroup()
      forecasts <- forecasts %>%
        dplyr::inner_join(
          weights %>% dplyr::select(date_origin, date, week_ahead, model, model_weight),
          by = c('date_origin', 'date', 'week_ahead', 'model')
        )
      write_csv(weights, file.path(model_path,
                                   paste0('model_weights_', model_name, '_', mode, '.csv')))
    } else {
      forecasts <- forecasts %>%
        dplyr::group_by(date_origin, date, week_ahead) %>%
        dplyr::mutate(model_weight = 1 / dplyr::n()) %>%
        dplyr::ungroup()
      write_csv(forecasts %>% dplyr::select(date_origin, date, week_ahead, model, model_weight),
                file.path(model_path, paste0('model_weights_', model_name, '_', mode, '.csv')))
    }
    
    mean_all <- forecasts %>%
      dplyr::group_by(date_origin, date, week_ahead) %>%
      dplyr::summarise(point_avg = weighted.mean(point_avg, model_weight),
                       .groups = 'drop') %>%
      dplyr::left_join(truth_check %>% dplyr::rename(true = lo),
                       by = 'date') %>%
      dplyr::arrange(date_origin, week_ahead) %>%
      dplyr::mutate(point = point_avg) %>%
      dplyr::select(date, true, week_ahead, point, point_avg)
    
    write_csv(audit, file.path(model_path,
                               paste0('membership_audit_', model_name, '_', mode, '.csv')))
    if (nrow(mean_all) == 0L) {
      stop('没有符合模型纳入规则且预测齐备的组合，请检查 membership_audit 文件。')
    }

    mean_history <- mean_all %>% dplyr::filter(is.finite(true), is.finite(point_avg))
    write_csv(mean_all, file.path(model_path,
                                  paste0('2forecast_', model_name, '_', mode, '.csv')))
    write_csv(mean_history, file.path(model_path,
                                      paste0('forecast_', model_name, '_', mode, '.csv')))
    print(data.frame(
      model = model_name, members = length(model_list),
      equal_share = equal_share,
      predictions = nrow(mean_all), historical_predictions = nrow(mean_history),
      excluded_combinations = sum(!audit$included)
    ))
    if (any(!audit$included)) {
      warning('部分组合模型缺失或预测无效，已排除，见 membership_audit 文件。')
    }
    invisible(mean_all)
  }
  
  self$MEAN <- function(model_name = "MEAN_nopeak") {
    combine_all(model_name, equal_share = 1)
  }
  self$AWAEshrink <- function(lambda_, equal_share = 0.75, history_weeks = 6L,
                             model_name = "HAWAE_nopeak") {
    combine_all(model_name, lambda_, equal_share = equal_share,
                history_weeks = history_weeks)
  }

  return(self)
}

# ===== 主程序：在原R脚本所在目录运行，沿用原路径规则 =====
model_list <- c(
  'ARIMA_rolling', 'GARCH_rolling', 'RF_rolling', 'XGB_rolling',
  'LGBM_rolling', 'CB_rolling',
  'LSTM_direct_multioutput_rolling',
  'GRU_direct_multioutput_weighted_rolling'
)
# 文件名大小写必须与实际单模型CSV一致。
mode <- 'test8_2023_add2'
origin_path <- dirname(dirname(getwd()))
rolling_start_date <- as.Date('2024-07-01')
report_delay_weeks <- 1L

history_weeks <- 6
# 沿用原定义：6周时权重衰减至起始值的1%，不是6周半衰期。
lambda_ <- -log(0.01) / history_weeks

my_avg_ensemble <- AVG_ENSEMBLE(
  model_list = model_list,
  forecasting_mode = mode,
  origin_path = origin_path,
  rolling_start_date = rolling_start_date,
  report_delay_weeks = report_delay_weeks
)

# 1. 全部模型等权平均
my_avg_ensemble$MEAN(model_name = 'MEAN')

# 2. 主结果：75%等权 + 25%自适应权重
my_avg_ensemble$AWAEshrink(
  lambda_ = lambda_, equal_share = 0.75,
  history_weeks = history_weeks, model_name = 'AWAEshrink'
)

# 3. 敏感性分析：纯自适应、以及不同等权收缩比例
my_avg_ensemble$AWAEshrink(
  lambda_ = lambda_, equal_share = 0,
  history_weeks = history_weeks, model_name = 'AWAEshrink0'
)
my_avg_ensemble$AWAEshrink(
  lambda_ = lambda_, equal_share = 0.25,
  history_weeks = history_weeks, model_name = 'AWAEshrink25'
)
my_avg_ensemble$AWAEshrink(
  lambda_ = lambda_, equal_share = 0.50,
  history_weeks = history_weeks, model_name = 'AWAEshrink50'
)

