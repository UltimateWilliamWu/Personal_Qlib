from qlib.contrib.data.handler import Alpha158
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data import D
import pandas as pd
import numpy as np
import qlib
import joblib
import lightgbm as lgb
import optuna
from optuna.samplers import TPESampler
import os

# ======= 参数区 =======
label = ["Ref($close, -5)/$close - 1"]
qlib_url = os.path.join("..", "..", "qlib_data", "cn_data")
instruments_para = "csi800"
MODEL_PATH = "results/lgb_model_CSI800_ltr.pkl"

# === 时间切片 ===
train_start_date = "2020-01-01"
train_end_date = "2024-12-31"

valid_start_date = "2025-01-01"
valid_mid_date = "2025-08-31"  # Optuna 调参用
valid_end_date = "2025-10-24"  # 用于最终评估

predict_date = "2025-11-03"
region = "cn"


# -------- 工具函数 --------
def get_prev_trading_date(predict_date: str) -> str:
    calendar = D.calendar(end_time=predict_date, freq="day")
    if len(calendar) < 2:
        raise ValueError(f"❌ 无法获取 {predict_date} 的前一个交易日")
    if pd.Timestamp(predict_date) == calendar[-1]:
        return calendar[-2]
    return calendar[-1]


def _safe_rank_bins(y: pd.Series, bins: int = 5) -> pd.Series:
    y = y.fillna(0)
    if len(y.unique()) < bins:
        return pd.Series([bins // 2] * len(y), index=y.index, dtype="int32")
    ranked = y.rank(method="first")
    labels = pd.qcut(ranked, bins, labels=False, duplicates="drop")
    return labels.fillna(bins // 2).astype("int32")


def prepare_data(dataset: DatasetH, segment: str, bins: int = 5):
    """分段prepare数据"""
    df = dataset.prepare(segment, col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    X_list, y_list, g_list = [], [], []
    for day, df_day in df.groupby(level=0):
        X_day = df_day["feature"].astype("float32").values
        y_raw = df_day["label"]
        if isinstance(y_raw, pd.DataFrame):
            y_raw = y_raw.iloc[:, 0]
        y_day = _safe_rank_bins(y_raw, bins=bins).values.astype("int32")
        if len(y_day) == 0:
            continue
        X_list.append(X_day)
        y_list.append(y_day)
        g_list.append(len(y_day))
    X = np.vstack(X_list).astype("float32")
    y = np.concatenate(y_list).astype("int32")
    groups = np.array(g_list, dtype="int32")
    return X, y, groups


# ======= 训练部分 =======
def train_model(model_path: str):
    handler = Alpha158(
        start_time=train_start_date,
        end_time=valid_end_date,
        instruments=instruments_para,
        fit_start_time=train_start_date,
        fit_end_time=train_end_date,
        label=label
    )
    handler.fetch()

    dataset = DatasetH(handler=handler, segments={
        "train": (train_start_date, train_end_date),
        "valid_tune": (valid_start_date, valid_mid_date),
    })

    print("[prepare] 训练集...")
    X_train, y_train, groups_train = prepare_data(dataset, "train", bins=5)
    print("[prepare] 验证集 (调参用)...")
    X_valid, y_valid, groups_valid = prepare_data(dataset, "valid_tune", bins=5)

    def objective(trial):
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [10],
            "boosting_type": "gbdt",
            "num_leaves": trial.suggest_int("num_leaves", 31, 255),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "n_estimators": 2000,
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
            "n_jobs": 8,
            "device": "cpu",
        }

        model = lgb.LGBMRanker(**params)
        model.fit(
            X_train, y_train,
            group=groups_train,
            eval_set=[(X_valid, y_valid)],
            eval_group=[groups_valid],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        score = model.best_score_["valid_0"]["ndcg@10"]
        return score

    # Optuna 搜索最优参数
    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))
    study.optimize(objective, n_trials=30)
    print("✅ 最优参数:", study.best_params)
    print("✅ 最优 NDCG@10:", study.best_value)

    # 最终训练使用 train + valid_tune 全部数据
    best_params = study.best_params
    best_params.update({
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [10, 20, 50],
        "n_estimators": 2000,
        "n_jobs": 8,
        "device": "cpu",
        "gpu_platform_id": 0,
        "gpu_device_id": 0,
        "gpu_use_dp": False,  # 避免双精度 OpenCL bug
        "max_bin": 255,  # 降低 GPU kernel 内存使用
        "force_col_wise": True,
    })

    X_full = np.vstack([X_train, X_valid]).astype("float32")
    y_full = np.concatenate([y_train, y_valid]).astype("int32")
    groups_full = np.concatenate([groups_train, groups_valid]).astype("int32")

    model = lgb.LGBMRanker(**best_params)
    model.fit(X_full, y_full, group=groups_full,
              callbacks=[lgb.log_evaluation(period=100)])
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    if os.path.exists(model_path):
        os.remove(model_path)
    joblib.dump(model, model_path)
    print(f"✅ 模型已保存至: {model_path}")
    return model


def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ 模型文件不存在：{model_path}")
    return joblib.load(model_path)


# ======= 预测 =======
def predict_positions_for_date(predict_date: str, topk: int, model_path: str):
    feature_date = get_prev_trading_date(predict_date)
    handler = Alpha158(
        start_time=feature_date,
        end_time=feature_date,
        instruments=instruments_para,
        fit_start_time=train_start_date,
        fit_end_time=train_end_date,
        label=label
    )
    handler.fetch()
    ds = DatasetH(handler=handler, segments={"infer": (feature_date, feature_date)})
    df_infer = ds.prepare("infer", col_set="feature", data_key=DataHandlerLP.DK_I)
    X_infer = df_infer.astype("float32").values
    model = load_model(model_path)
    scores = model.predict(X_infer)
    pred_signal = pd.Series(scores, index=df_infer.index)
    top_stocks = pred_signal.sort_values(ascending=False).head(topk)
    weight = 1.0 / len(top_stocks)
    df_result = pd.DataFrame({
        "stock": [idx[-1] for idx in top_stocks.index],
        "weight": weight,
        "signal": top_stocks.values,
        "buy_date": predict_date
    }).reset_index(drop=True)
    return df_result, pred_signal


# ======= 评估函数 =======
def evaluate_on_segment(dataset: DatasetH, model, segment: str = "valid_eval", topk: int = 20, n_bins: int = 10):
    """在指定 segment 上评估：RankIC、TopK、Long-Short Spread"""
    df_seg = dataset.prepare(segment, col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    X_seg = df_seg["feature"].astype("float32").values
    y_seg = df_seg["label"]
    if isinstance(y_seg, pd.DataFrame):
        y_seg = y_seg.iloc[:, 0]
    pred = model.predict(X_seg)
    res = pd.DataFrame({"pred": pred, "ret": y_seg.values}, index=df_seg.index)

    # RankIC
    def _rank_ic_one_day(d):
        rp = d["pred"].rank(method="first")
        rr = d["ret"].rank(method="first")
        return rp.corr(rr)

    ic_daily = res.groupby(level=0).apply(_rank_ic_one_day).dropna()
    rank_ic_mean = float(ic_daily.mean())
    rank_ic_std = float(ic_daily.std(ddof=1))
    rank_ic_ir = rank_ic_mean / rank_ic_std if rank_ic_std > 0 else float("nan")

    # TopK 命中率
    def _topk_stats_one_day(d):
        s = d.sort_values("pred", ascending=False).head(topk)["ret"]
        return pd.Series({"avg_ret": s.mean(), "hit_rate": (s > 0).mean()})

    topk_day = res.groupby(level=0).apply(_topk_stats_one_day)
    avg_topk_ret = float(topk_day["avg_ret"].mean())
    avg_topk_hit = float(topk_day["hit_rate"].mean())

    # 多空价差
    def _decile_spread_one_day(d, q=n_bins):
        ranks = d["pred"].rank(method="first")
        try:
            buckets = pd.qcut(ranks, q, labels=False, duplicates="drop")
        except ValueError:
            return 0.0
        d = d.assign(bucket=buckets)
        top_mean = d.loc[d["bucket"] == d["bucket"].max(), "ret"].mean()
        bot_mean = d.loc[d["bucket"] == d["bucket"].min(), "ret"].mean()
        return float(top_mean - bot_mean)

    spread_daily = res.groupby(level=0).apply(_decile_spread_one_day, q=n_bins)
    long_short_spread = float(spread_daily.mean())

    print(f"\n==== {segment} 评估结果 ====")
    print(f"RankIC: {rank_ic_mean:.4f} | IR: {rank_ic_ir:.3f}")
    print(f"Top{topk} 平均未来收益: {avg_topk_ret:.4%}")
    print(f"Top{topk} 命中率: {avg_topk_hit:.2%}")
    print(f"Top-{n_bins} vs Bottom-{n_bins} Spread: {long_short_spread:.4%}")

    return {
        "rank_ic_mean": rank_ic_mean,
        "rank_ic_ir": rank_ic_ir,
        "avg_topk_ret": avg_topk_ret,
        "avg_topk_hit": avg_topk_hit,
        "long_short_spread": long_short_spread,
    }


def market_hit_rate(dataset: DatasetH, segment: str = "valid_eval") -> float:
    """计算市场整体上涨概率"""
    df = dataset.prepare(segment, col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    y = df["label"]
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    hit_rate = (y > 0).mean()
    print(f"📊 {segment} 市场上涨概率: {hit_rate:.2%}")
    return float(hit_rate)


# ======= 主程序入口 =======
if __name__ == "__main__":
    qlib.init(provider_uri=qlib_url, region=region)

    # 加载或训练模型
    model = load_model(MODEL_PATH)
    # model = train_model(MODEL_PATH)

    handler = Alpha158(
        start_time=train_start_date,
        end_time=valid_end_date,
        instruments=instruments_para,
        fit_start_time=train_start_date,
        fit_end_time=train_end_date,
        label=label
    )
    handler.fetch()

    dataset = DatasetH(handler=handler, segments={
        "train": (train_start_date, train_end_date),
        "valid_tune": (valid_start_date, valid_mid_date),
        "valid_eval": (valid_mid_date, valid_end_date),
    })

    # === 评估：只看 valid_eval（未参与调参）
    metrics = evaluate_on_segment(dataset, model, segment="valid_eval", topk=10, n_bins=10)
    market_hr = market_hit_rate(dataset, "valid_eval")
    print(f"策略 Top10 命中率: {metrics['avg_topk_hit']:.2%} | 市场基准: {market_hr:.2%}")

    # === 实盘预测 ===
    df_pos, pred_signal = predict_positions_for_date(predict_date, topk=10, model_path=MODEL_PATH)
    print(df_pos.head(20))
