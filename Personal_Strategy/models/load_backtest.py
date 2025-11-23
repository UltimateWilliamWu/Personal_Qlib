import qlib
import pandas as pd
import numpy as np
import joblib
import os
from qlib.contrib.data.handler import Alpha158
from qlib.data.dataset import DatasetH, DataHandlerLP
from qlib.data import D

# ========== 参数 ==========
qlib_url = "C:\\Users\\22363\\.qlib\\qlib_data\\cn_data"
region = "cn"
MODEL_PATH = "results/lgb_model_CSI800_ltr.pkl"
label = ["Ref($close, -5)/$close - 1"]
instruments_para = "csi800"
start_date = "2025-01-01"
end_date = "2025-09-10"


# ========== 工具函数 ==========
def check_stock_returns(stock: str, start: str, end: str):
    """
    检查某只股票的 5 日收益分布，用复权价来计算。
    stock: 股票代码，例如 "SH601360"
    start, end: 时间区间
    """
    # 拉行情（复权价）
    df = D.features([stock], ["$close"], start_time=start, end_time=end)
    df = df.droplevel("instrument")  # 去掉 instrument 索引，保留日期

    # 计算未来 5 日收益
    df["5d_ret"] = df["$close"].shift(-5) / df["$close"] - 1

    print(f"===== {stock} {start} ~ {end} 的 5日收益分布 =====")
    print(df["5d_ret"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]))
    print("\n示例数据:")
    print(df.head(15))
    return df


def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ 模型文件不存在: {model_path}")
    return joblib.load(model_path)


def evaluate_on_valid_plus(
        dataset,
        model,
        segment: str = "valid",
        topk: int = 10,
        n_bins: int = 10,
        min_names_per_day: int = 30,
):
    """
    截面评估：
    - IC、RankIC、IR
    - TopK 平均未来收益、命中率
    - Precision@K
    - 分位多空
    - TopK 换手率
    - 覆盖率
    """
    df = dataset.prepare(segment, col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    y = df["label"]
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    if list(df.index.names) == ["instrument", "datetime"]:
        df = df.swaplevel(0, 1).sort_index()
        y = y.reindex(df.index)
    else:
        df = df.sort_index()

    # 预测
    X = df["feature"].astype("float32").values
    pred = model.predict(X)
    res = pd.DataFrame({"pred": pred, "ret": y.values}, index=df.index)

    days = res.index.get_level_values(0).unique()
    records = []
    prev_topk_names = None

    for day in days:
        d = res.xs(day, level=0).replace([np.inf, -np.inf], np.nan).dropna()
        if len(d) < max(min_names_per_day, 5):
            continue

        ic = d["pred"].corr(d["ret"], method="pearson")
        rank_ic = d["pred"].corr(d["ret"], method="spearman")

        d_sorted = d.sort_values("pred", ascending=False)
        topk_slice = d_sorted.head(topk)
        topk_avg_ret = topk_slice["ret"].mean()
        topk_hit = (topk_slice["ret"] > 0).mean()

        true_topk = d.sort_values("ret", ascending=False).head(topk).index
        pred_topk = topk_slice.index
        precision_at_k = len(set(true_topk).intersection(set(pred_topk))) / topk

        try:
            ranks = d["pred"].rank(method="first")
            buckets = pd.qcut(ranks, n_bins, labels=False, duplicates="drop")
            d_bins = d.assign(bucket=buckets)
            top_bin = d_bins["bucket"].max()
            bot_bin = d_bins["bucket"].min()
            long_short_spread = (
                    d_bins.loc[d_bins["bucket"] == top_bin, "ret"].mean()
                    - d_bins.loc[d_bins["bucket"] == bot_bin, "ret"].mean()
            )
        except ValueError:
            long_short_spread = np.nan

        turnover = np.nan
        if prev_topk_names is not None:
            changed = len(set(prev_topk_names).symmetric_difference(set(pred_topk)))
            turnover = changed / (2 * topk)
        prev_topk_names = list(pred_topk)

        records.append({
            "date": day,
            "n_names": len(d),
            "IC": ic,
            "RankIC": rank_ic,
            "TopK_avg_ret": topk_avg_ret,
            "TopK_hit": topk_hit,
            "Precision@K": precision_at_k,
            f"Spread_{n_bins}": long_short_spread,
            "TopK_turnover": turnover,
        })

    daily_df = pd.DataFrame.from_records(records).set_index("date").sort_index()

    def _mean_std_ir(s):
        s = s.dropna()
        if len(s) < 2:
            return np.nan, np.nan, np.nan
        m, sd = s.mean(), s.std(ddof=1)
        ir = (m / sd) if sd > 0 else np.nan
        return float(m), float(sd), float(ir)

    ic_mean, ic_std, ic_ir = _mean_std_ir(daily_df["IC"])
    ric_mean, ric_std, ric_ir = _mean_std_ir(daily_df["RankIC"])

    metrics = {
        "IC_mean": ic_mean,
        "IC_std": ic_std,
        "IC_IR": ic_ir,
        "RankIC_mean": ric_mean,
        "RankIC_std": ric_std,
        "RankIC_IR": ric_ir,
        "TopK_avg_ret_daily_mean": float(daily_df["TopK_avg_ret"].dropna().mean()),
        "TopK_hit_daily_mean": float(daily_df["TopK_hit"].dropna().mean()),
        "Precision@K_daily_mean": float(daily_df["Precision@K"].dropna().mean()),
        f"Spread_{n_bins}_daily_mean": float(daily_df[f"Spread_{n_bins}"].dropna().mean()),
        "TopK_turnover_daily_mean": float(daily_df["TopK_turnover"].dropna().mean()),
        "coverage_median": float(daily_df["n_names"].median()),
        "days_evaluated": int(len(daily_df)),
    }

    print("\n==== Cross-sectional Metrics ====")
    print(f"IC      mean={metrics['IC_mean']:.4f}  std={metrics['IC_std']:.4f}  IR={metrics['IC_IR']:.3f}")
    print(f"RankIC  mean={metrics['RankIC_mean']:.4f}  std={metrics['RankIC_std']:.4f}  IR={metrics['RankIC_IR']:.3f}")
    print(f"Top{topk} avg future ret (daily mean): {metrics['TopK_avg_ret_daily_mean']:.4%}")
    print(f"Top{topk} hit-rate (daily mean):       {metrics['TopK_hit_daily_mean']:.2%}")
    print(f"Precision@{topk} (daily mean):         {metrics['Precision@K_daily_mean']:.2%}")
    print(f"Decile spread (daily mean):            {metrics[f'Spread_{n_bins}_daily_mean']:.4%}")
    print(f"Top{topk} turnover (daily mean):       {metrics['TopK_turnover_daily_mean']:.2%}")
    print(f"Coverage median (names/day):           {metrics['coverage_median']:.0f}")
    print(f"Days evaluated:                        {metrics['days_evaluated']}")

    return metrics, daily_df


# ========== 主入口 ==========
if __name__ == "__main__":
    qlib.init(provider_uri=qlib_url, region=region)

    print("📌 加载模型...")
    model = load_model(MODEL_PATH)

    print("📌 构建数据集...")
    handler = Alpha158(
        start_time=start_date,
        end_time=end_date,
        instruments=instruments_para,
        fit_start_time=start_date,
        fit_end_time=end_date,
        label=label,
    )
    handler.fetch()
    dataset = DatasetH(handler=handler, segments={"valid": (start_date, end_date)})

    print("📌 开始评估...")
    metrics, daily_df = evaluate_on_valid_plus(dataset, model, segment="valid", topk=10, n_bins=10)

    daily_df.to_csv("cs_daily_metrics.csv", encoding="utf-8-sig")
    print("📁 每日指标已保存到 cs_daily_metrics.csv")
    check_stock_returns("SH601360", "2025-01-01", "2025-09-10")
