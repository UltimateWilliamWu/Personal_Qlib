import json
import os
from itertools import product

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from qlib import init as qlib_init
from qlib.data import D
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.contrib.data.handler import Alpha158

# -------- Config --------
QLIB_DATA_URI = os.path.join("..", "..", "qlib_data", "cn_data")
INSTRUMENTS = "csi800"
REGION = "cn"

LABEL_EXPR = ["Ref($close, -5)/$close - 1"]
HORIZON = 5
TRAIN_START = "2020-01-01"
VALID_START = "2025-01-01"
VALID_MID = "2025-08-31"
VALID_END = "2025-10-24"
PREDICT_DATE = "2025-11-03"

LGB_PATH = "../models/lgb_model_CSI800_ltr.pkl"
CAT_PATH = "../models/catboost_ranker.pkl"
XGB_PATH = "../models/xgb_ranker.pkl"
WEIGHT_PATH = "../models/ensemble_weights.json"


# -------- Helpers --------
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


def get_segment_xy(dataset: DatasetH, segment: str):
    df = dataset.prepare(segment, col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    X = df["feature"].astype("float32").values
    y = df["label"]
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    y = y.values
    return X, y, df.index


def rank_ic_daily(scores: pd.Series, y: pd.Series):
    def _ic(d):
        return d["score"].rank(method="first").corr(d["ret"].rank(method="first"))
    df = pd.DataFrame({"score": scores, "ret": y}, index=scores.index)
    ic = df.groupby(level=0).apply(_ic).dropna()
    return float(ic.mean())


def topk_stats(scores: pd.Series, y: pd.Series, topk: int = 10):
    df = pd.DataFrame({"score": scores, "ret": y}, index=scores.index)
    df = df.dropna()

    def _topk_day(d):
        s = d.sort_values("score", ascending=False).head(topk)["ret"]
        return pd.Series({"avg_ret": s.mean(), "hit_rate": (s > 0).mean()})

    topk_daily = df.groupby(level=0).apply(_topk_day)
    avg_ret = float(topk_daily["avg_ret"].mean())
    hit_rate = float(topk_daily["hit_rate"].mean())
    return avg_ret, hit_rate


def grid_search_weights(preds: dict, y: pd.Series, step: float = 0.1):
    # preds: name -> pandas Series (index aligned)
    names = list(preds.keys())
    ic_single = {n: rank_ic_daily(preds[n], y) for n in names}
    best_single_name = max(ic_single, key=ic_single.get)
    best_single_score = ic_single[best_single_name]

    best_w = None
    best_score = -1e9
    grid = np.arange(0, 1 + 1e-9, step)
    for w1, w2, w3 in product(grid, repeat=3):
        if abs(w1 + w2 + w3 - 1) > 1e-6:
            continue
        w = np.array([w1, w2, w3])
        if (w < 0).any():
            continue
        combo = w1 * preds[names[0]] + w2 * preds[names[1]] + w3 * preds[names[2]]
        ic = rank_ic_daily(combo, y)
        if ic > best_score:
            best_score = ic
            best_w = {names[0]: w1, names[1]: w2, names[2]: w3}

    if best_score < best_single_score:
        # fallback to best single
        return {names[0]: 1.0 if names[0] == best_single_name else 0.0,
                names[1]: 1.0 if names[1] == best_single_name else 0.0,
                names[2]: 1.0 if names[2] == best_single_name else 0.0}, best_single_score
    return best_w, best_score


def load_models():
    if not os.path.exists(LGB_PATH):
        raise FileNotFoundError(LGB_PATH)
    if not os.path.exists(CAT_PATH):
        raise FileNotFoundError(CAT_PATH)
    if not os.path.exists(XGB_PATH):
        raise FileNotFoundError(XGB_PATH)
    lgb_model = joblib.load(LGB_PATH)
    cat_model = joblib.load(CAT_PATH)
    xgb_model = joblib.load(XGB_PATH)
    return lgb_model, cat_model, xgb_model


def compute_preds(models, X, index):
    lgb_model, cat_model, xgb_model = models
    pred_lgb = pd.Series(lgb_model.predict(X), index=index, name="lgb")
    pred_cat = pd.Series(cat_model.predict(X), index=index, name="cat")
    pred_xgb = pd.Series(xgb_model.predict(X), index=index, name="xgb")
    return {"lgb": pred_lgb, "cat": pred_cat, "xgb": pred_xgb}


def save_weights(weights: dict):
    os.makedirs(os.path.dirname(WEIGHT_PATH), exist_ok=True)
    with open(WEIGHT_PATH, "w", encoding="utf-8") as f:
        json.dump(weights, f, indent=2)
    print(f"[save] ensemble weights -> {WEIGHT_PATH}")


def load_weights():
    if not os.path.exists(WEIGHT_PATH):
        return None
    with open(WEIGHT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def ensemble_predict(preds: dict, weights: dict):
    return sum(weights[k] * preds[k] for k in preds)


def get_prev_trading_date(predict_date: str) -> str:
    calendar = D.calendar(end_time=predict_date, freq="day")
    if len(calendar) < 2:
        raise ValueError(f"cannot get previous trading date for {predict_date}")
    if pd.Timestamp(predict_date) == calendar[-1]:
        return calendar[-2]
    return calendar[-1]


def predict_positions_for_date(predict_date: str, topk: int, weights: dict, models):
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

    preds = compute_preds(models, X_infer, df_infer.index)
    fused = ensemble_predict(preds, weights)
    top_stocks = fused.sort_values(ascending=False).head(topk)
    weight = 1.0 / len(top_stocks)
    df_result = pd.DataFrame({
        "stock": [idx[-1] for idx in top_stocks.index],
        "weight": weight,
        "signal": top_stocks.values,
        "buy_date": predict_date,
    }).reset_index(drop=True)
    return df_result, fused


if __name__ == "__main__":
    qlib_init(provider_uri=QLIB_DATA_URI, region=REGION)

    segs = safe_segments()
    handler = build_handler(end_time=segs["valid_eval"][1])
    dataset = DatasetH(handler=handler, segments={
        "train": segs["train"],
        "valid_tune": segs["valid_tune"],
        "valid_eval": segs["valid_eval"],
    })

    X_eval, y_eval, idx_eval = get_segment_xy(dataset, "valid_eval")
    models = load_models()
    preds = compute_preds(models, X_eval, idx_eval)

    best_w, best_ic = grid_search_weights(preds, pd.Series(y_eval, index=idx_eval), step=0.1)
    print("[ensemble] best weights by IC:", best_w, "IC:", best_ic)
    save_weights(best_w)

    # compute metrics for each model and ensemble
    metrics = {"models": {}}
    for name, series in preds.items():
        ic = rank_ic_daily(series, pd.Series(y_eval, index=idx_eval))
        avg_ret, hit_rate = topk_stats(series, pd.Series(y_eval, index=idx_eval), topk=10)
        metrics["models"][name] = {"ic": ic, "top10_avg_ret": avg_ret, "top10_hit": hit_rate}
    fused = ensemble_predict(preds, best_w)
    ic_fused = rank_ic_daily(fused, pd.Series(y_eval, index=idx_eval))
    avg_ret_fused, hit_rate_fused = topk_stats(fused, pd.Series(y_eval, index=idx_eval), topk=10)
    metrics["ensemble"] = {
        "weights": best_w,
        "ic": ic_fused,
        "top10_avg_ret": avg_ret_fused,
        "top10_hit": hit_rate_fused,
    }
    os.makedirs(os.path.dirname(WEIGHT_PATH), exist_ok=True)
    metrics_path = os.path.join(os.path.dirname(WEIGHT_PATH), "ensemble_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[save] metrics -> {metrics_path}")

    # plot IC bar chart
    names = list(preds.keys()) + ["ensemble"]
    ic_vals = [metrics["models"][n]["ic"] for n in preds.keys()] + [metrics["ensemble"]["ic"]]
    plt.figure(figsize=(6, 4))
    plt.bar(names, ic_vals, color="#4C72B0")
    plt.ylabel("RankIC")
    plt.title("IC (valid_eval)")
    plt.tight_layout()
    ic_plot_path = os.path.join(os.path.dirname(WEIGHT_PATH), "ensemble_ic.png")
    plt.savefig(ic_plot_path)
    plt.close()
    print(f"[save] IC plot -> {ic_plot_path}")

    df_pos, _ = predict_positions_for_date(PREDICT_DATE, topk=10, weights=best_w, models=models)
    print(df_pos.head(20))
