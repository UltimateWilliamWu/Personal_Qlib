import os
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
from optuna.samplers import TPESampler

from qlib import init as qlib_init
from qlib.data import D
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.contrib.data.handler import Alpha158

# -------- Config --------
LABEL_EXPR = ["Ref($close, -5)/$close - 1"]
QLIB_DATA_URI = os.path.join("..", "..", "qlib_data", "cn_data")
INSTRUMENTS = "csi800"
REGION = "cn"
MODEL_PATH = "../models/xgb_ranker.pkl"
DEVICE = "cuda"  # set to "cpu" if your xgboost build lacks GPU

HORIZON = 5
CV_SPLITS = 3
EMBARGO_DAYS = 5

TRAIN_START = "2020-01-01"
VALID_START = "2025-01-01"
VALID_MID = "2025-08-31"
VALID_END = "2025-10-24"


# -------- Calendar helpers --------
def shift_trading_day(date_str: str, offset: int) -> str:
    cal = pd.Index(D.calendar(start_time=TRAIN_START, end_time=VALID_END, freq="day"))
    if len(cal) == 0:
        raise ValueError("Empty trading calendar, please run qlib.init with correct data path.")
    ts = pd.Timestamp(date_str)
    pos = cal.searchsorted(ts, side="right") - 1
    if pos < 0:
        raise ValueError(f"{date_str} has no prior trading day in calendar range.")
    pos_target = pos + offset
    if pos_target < 0 or pos_target >= len(cal):
        raise ValueError(f"{date_str} offset {offset} out of calendar range.")
    return str(cal[pos_target].date())


def safe_segments() -> dict:
    train_end_safe = shift_trading_day(VALID_START, -HORIZON)
    valid_tune_end_safe = shift_trading_day(VALID_MID, -HORIZON)
    valid_eval_end_safe = shift_trading_day(VALID_END, -HORIZON)
    return {
        "train": (TRAIN_START, train_end_safe),
        "valid_tune": (VALID_START, valid_tune_end_safe),
        "valid_eval": (VALID_MID, valid_eval_end_safe),
    }


# -------- Data prep --------
def _safe_rank_bins(y: pd.Series, bins: int = 5) -> pd.Series:
    y = y.fillna(0)
    if len(y.unique()) < bins:
        return pd.Series([bins // 2] * len(y), index=y.index, dtype="int32")
    ranked = y.rank(method="first")
    labels = pd.qcut(ranked, bins, labels=False, duplicates="drop")
    return labels.fillna(bins // 2).astype("int32")


def prepare_data(dataset: DatasetH, segment: str, bins: int = 5) -> Tuple[np.ndarray, np.ndarray, List[int], List[Tuple[str, int, int]]]:
    df = dataset.prepare(segment, col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    X_list, y_list, groups, day_slices = [], [], [], []
    offset = 0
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
        groups.append(len(y_day))
        day_slices.append((day, offset, offset + len(y_day)))
        offset += len(y_day)
    X = np.vstack(X_list).astype("float32")
    y = np.concatenate(y_list).astype("int32")
    return X, y, groups, day_slices


def build_handler(end_time: str):
    segs = safe_segments()
    handler = Alpha158(
        start_time=TRAIN_START,
        end_time=end_time,
        instruments=INSTRUMENTS,
        fit_start_time=TRAIN_START,
        fit_end_time=segs["train"][1],
        label=LABEL_EXPR,
    )
    handler.fetch()
    return handler


def _build_purged_cv(day_slices, embargo_days: int, n_splits: int):
    n_days = len(day_slices)
    fold_sizes = np.full(n_splits, n_days // n_splits, dtype=int)
    fold_sizes[: n_days % n_splits] += 1
    starts = np.concatenate(([0], np.cumsum(fold_sizes)[:-1]))
    folds = []
    for i in range(n_splits):
        val_start_day = starts[i]
        val_end_day = val_start_day + fold_sizes[i]
        train_days = []
        for d in range(n_days):
            if (d >= val_start_day - embargo_days) and (d < val_end_day + embargo_days):
                continue
            train_days.append(d)

        def _idx_from_days(days):
            idxs = [np.arange(day_slices[d][1], day_slices[d][2]) for d in days]
            return np.concatenate(idxs) if idxs else np.array([], dtype=int)

        def _groups_from_days(days):
            return [day_slices[d][2] - day_slices[d][1] for d in days]

        train_idx = _idx_from_days(train_days)
        val_idx = _idx_from_days(range(val_start_day, val_end_day))
        train_group = _groups_from_days(train_days)
        val_group = _groups_from_days(range(val_start_day, val_end_day))
        folds.append((train_idx, val_idx, train_group, val_group))
    return folds


# -------- Train --------
def train_model(model_path: str):
    segs = safe_segments()
    handler = build_handler(end_time=segs["valid_eval"][1])
    dataset = DatasetH(handler=handler, segments={
        "train": segs["train"],
        "valid_tune": segs["valid_tune"],
    })
    print("[prepare] train...")
    X_train, y_train, g_train, slices_train = prepare_data(dataset, "train", bins=5)
    print("[prepare] valid_tune...")
    X_valid, y_valid, g_valid, slices_valid = prepare_data(dataset, "valid_tune", bins=5)

    X_all = np.vstack([X_train, X_valid]).astype("float32")
    y_all = np.concatenate([y_train, y_valid]).astype("int32")
    g_all = np.concatenate([g_train, g_valid]).astype("int32")

    offset = len(y_train)
    slices_valid_adj = [(d, s + offset, e + offset) for (d, s, e) in slices_valid]
    all_slices = slices_train + slices_valid_adj
    cv_folds = _build_purged_cv(all_slices, embargo_days=EMBARGO_DAYS, n_splits=CV_SPLITS)

    def objective(trial):
        params = {
            "objective": "rank:ndcg",
            "eval_metric": "ndcg@10",
            "max_depth": trial.suggest_int("max_depth", 5, 10),
            "eta": trial.suggest_float("eta", 0.02, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 5.0, 50.0),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "lambda": trial.suggest_float("lambda", 1.0, 15.0),
            "alpha": trial.suggest_float("alpha", 0.0, 5.0),
            "n_estimators": 1500,
            "tree_method": "hist",
            "device": DEVICE,
        }
        scores = []
        for train_idx, val_idx, train_group, val_group in cv_folds:
            model = xgb.XGBRanker(**params)
            model.fit(
                X_all[train_idx], y_all[train_idx],
                group=train_group,
                eval_set=[(X_all[val_idx], y_all[val_idx])],
                eval_group=[val_group],
                verbose=False,
                early_stopping_rounds=100,
            )
            score = model.best_score if model.best_score is not None else model.evals_result_()["validation_0"]["ndcg@10"][-1]
            scores.append(score)
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))
    study.optimize(objective, n_trials=30)
    print("[tune] best params", study.best_params)
    print("[tune] best NDCG@10", study.best_value)

    best_params = study.best_params
    best_params.update({
        "objective": "rank:ndcg",
        "eval_metric": "ndcg@10",
        "n_estimators": 2000,
        "tree_method": "hist",
        "device": DEVICE,
    })

    model = xgb.XGBRanker(**best_params)
    model.fit(
        X_all, y_all,
        group=g_all,
        verbose=200,
        early_stopping_rounds=100,
    )

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    if os.path.exists(model_path):
        os.remove(model_path)
    joblib.dump(model, model_path)
    print(f"[save] model saved: {model_path}")
    return model


def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"model file not found: {model_path}")
    return joblib.load(model_path)


# -------- Inference / Evaluation --------
def get_prev_trading_date(predict_date: str) -> str:
    calendar = D.calendar(end_time=predict_date, freq="day")
    if len(calendar) < 2:
        raise ValueError(f"cannot get previous trading date for {predict_date}")
    if pd.Timestamp(predict_date) == calendar[-1]:
        return calendar[-2]
    return calendar[-1]


def predict_positions_for_date(predict_date: str, topk: int, model_path: str):
    feature_date = get_prev_trading_date(predict_date)
    handler = Alpha158(
        start_time=feature_date,
        end_time=feature_date,
        instruments=INSTRUMENTS,
        fit_start_time=TRAIN_START,
        fit_end_time=safe_segments()["train"][1],
        label=LABEL_EXPR,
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
        "buy_date": predict_date,
    }).reset_index(drop=True)
    return df_result, pred_signal


def evaluate_on_segment(dataset: DatasetH, model, segment: str = "valid_eval", topk: int = 20, n_bins: int = 10):
    df_seg = dataset.prepare(segment, col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    X_seg = df_seg["feature"].astype("float32").values
    y_seg = df_seg["label"]
    if isinstance(y_seg, pd.DataFrame):
        y_seg = y_seg.iloc[:, 0]
    pred = model.predict(X_seg)
    res = pd.DataFrame({"pred": pred, "ret": y_seg.values}, index=df_seg.index)

    def _rank_ic_one_day(d):
        rp = d["pred"].rank(method="first")
        rr = d["ret"].rank(method="first")
        return rp.corr(rr)

    ic_daily = res.groupby(level=0).apply(_rank_ic_one_day).dropna()
    rank_ic_mean = float(ic_daily.mean())
    rank_ic_std = float(ic_daily.std(ddof=1))
    rank_ic_ir = rank_ic_mean / rank_ic_std if rank_ic_std > 0 else float("nan")

    def _topk_stats_one_day(d):
        s = d.sort_values("pred", ascending=False).head(topk)["ret"]
        return pd.Series({"avg_ret": s.mean(), "hit_rate": (s > 0).mean()})

    topk_day = res.groupby(level=0).apply(_topk_stats_one_day)
    avg_topk_ret = float(topk_day["avg_ret"].mean())
    avg_topk_hit = float(topk_day["hit_rate"].mean())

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

    print(f"\n==== {segment} ====")
    print(f"RankIC: {rank_ic_mean:.4f} | IR: {rank_ic_ir:.3f}")
    print(f"Top{topk} avg future return: {avg_topk_ret:.4%}")
    print(f"Top{topk} hit rate: {avg_topk_hit:.2%}")
    print(f"Top-{n_bins} vs Bottom-{n_bins} spread: {long_short_spread:.4%}")

    return {
        "rank_ic_mean": rank_ic_mean,
        "rank_ic_ir": rank_ic_ir,
        "avg_topk_ret": avg_topk_ret,
        "avg_topk_hit": avg_topk_hit,
        "long_short_spread": long_short_spread,
    }


def market_hit_rate(dataset: DatasetH, segment: str = "valid_eval") -> float:
    df = dataset.prepare(segment, col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    y = df["label"]
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    hit_rate = (y > 0).mean()
    print(f"market up-prob in {segment}: {hit_rate:.2%}")
    return float(hit_rate)


if __name__ == "__main__":
    qlib_init(provider_uri=QLIB_DATA_URI, region=REGION)
    # train if not exists; else load
    model = train_model(MODEL_PATH) if not os.path.exists(MODEL_PATH) else load_model(MODEL_PATH)

    segs = safe_segments()
    handler = build_handler(end_time=segs["valid_eval"][1])
    dataset = DatasetH(handler=handler, segments={
        "train": segs["train"],
        "valid_tune": segs["valid_tune"],
        "valid_eval": segs["valid_eval"],
    })

    metrics = evaluate_on_segment(dataset, model, segment="valid_eval", topk=10, n_bins=10)
    market_hr = market_hit_rate(dataset, "valid_eval")
    print(f"Top10 hit {metrics['avg_topk_hit']:.2%} | market baseline {market_hr:.2%}")

    df_pos, _ = predict_positions_for_date(VALID_END, topk=10, model_path=MODEL_PATH)
    print(df_pos.head(20))
