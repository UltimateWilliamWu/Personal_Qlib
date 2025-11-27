import os
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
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
MODEL_PATH = "../models/catboost_ranker.pkl"

HORIZON = 5
CV_SPLITS = 3
EMBARGO_DAYS = 5

TRAIN_START = "2020-01-01"
VALID_START = "2025-01-01"
VALID_MID = "2025-08-31"
VALID_END = "2025-10-24"
PREDICT_DATE = "2025-11-03"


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
def prepare_data(dataset: DatasetH, segment: str) -> Tuple[np.ndarray, np.ndarray, List[int], List[Tuple[str, int, int]]]:
    df = dataset.prepare(segment, col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    X_list, y_list, groups, day_slices = [], [], [], []
    offset = 0
    for day, df_day in df.groupby(level=0):
        X_day = df_day["feature"].astype("float32").values
        y_raw = df_day["label"]
        if isinstance(y_raw, pd.DataFrame):
            y_raw = y_raw.iloc[:, 0]
        y_day = y_raw.values.astype("float32")
        if len(y_day) == 0:
            continue
        X_list.append(X_day)
        y_list.append(y_day)
        groups.append(len(y_day))
        day_slices.append((day, offset, offset + len(y_day)))
        offset += len(y_day)
    X = np.vstack(X_list).astype("float32")
    y = np.concatenate(y_list).astype("float32")
    group_id = []
    for i, g in enumerate(groups):
        group_id.extend([i] * g)
    return X, y, group_id, day_slices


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

        def _group_id_from_days(days):
            ids = []
            for d in days:
                start, end = day_slices[d][1], day_slices[d][2]
                ids.extend([d] * (end - start))
            return np.array(ids, dtype=int)

        train_idx = _idx_from_days(train_days)
        val_idx = _idx_from_days(range(val_start_day, val_end_day))
        train_gid = _group_id_from_days(train_days)
        val_gid = _group_id_from_days(range(val_start_day, val_end_day))
        folds.append((train_idx, val_idx, train_gid, val_gid))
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
    X_train, y_train, gid_train, slices_train = prepare_data(dataset, "train")
    print("[prepare] valid_tune...")
    X_valid, y_valid, gid_valid, slices_valid = prepare_data(dataset, "valid_tune")

    X_all = np.vstack([X_train, X_valid]).astype("float32")
    y_all = np.concatenate([y_train, y_valid]).astype("float32")
    gid_valid_adj = [g + len(slices_train) for g in gid_valid]
    gid_all = np.concatenate([gid_train, gid_valid_adj]).astype(int)

    offset = len(y_train)
    slices_valid_adj = [(d, s + offset, e + offset) for (d, s, e) in slices_valid]
    all_slices = slices_train + slices_valid_adj
    cv_folds = _build_purged_cv(all_slices, embargo_days=EMBARGO_DAYS, n_splits=CV_SPLITS)

    def objective(trial):
        params = {
            "loss_function": "YetiRank",
            "iterations": 2000,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "depth": trial.suggest_int("depth", 5, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
            "border_count": 254,
            "random_strength": trial.suggest_float("random_strength", 0.5, 10.0),
            "task_type": "GPU",
            "eval_metric": "NDCG",
            "verbose": False,
        }
        scores = []
        for train_idx, val_idx, train_gid, val_gid in cv_folds:
            train_pool = Pool(X_all[train_idx], label=y_all[train_idx], group_id=train_gid)
            val_pool = Pool(X_all[val_idx], label=y_all[val_idx], group_id=val_gid)
            model = CatBoostRanker(**params)
            model.fit(train_pool, eval_set=val_pool, use_best_model=True, early_stopping_rounds=100)
            try:
                best_score_dict = model.get_best_score()
                val_dict = best_score_dict.get("validation") or best_score_dict.get("valid") or {}
                if val_dict:
                    scores.append(float(list(val_dict.values())[0]))
                    continue
            except Exception:
                pass
            metrics = model.eval_metrics(val_pool, metrics=["NDCG:top=10"])
            key_name = next(iter(metrics.keys()))
            scores.append(float(np.mean(metrics[key_name])))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))
    study.optimize(objective, n_trials=25)
    print("[tune] best params", study.best_params)
    print("[tune] best NDCG@10", study.best_value)

    best_params = study.best_params
    best_params.update({
        "loss_function": "YetiRank",
        "iterations": 3000,
        "task_type": "GPU",
        "eval_metric": "NDCG",
        "verbose": 200,
    })

    full_pool = Pool(X_all, label=y_all, group_id=gid_all)
    model = CatBoostRanker(**best_params)
    model.fit(full_pool)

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

    df_pos, _ = predict_positions_for_date(PREDICT_DATE, topk=10, model_path=MODEL_PATH)
    print(df_pos.head(20))
