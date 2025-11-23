# -*- coding: utf-8 -*-
"""
Transformer_Evaluate.py (方案 B: 卖出日一次性记账版)
- 加载 Transformer 模型
- 在验证集上做预测
- 输出 RankIC / TopK / BottomK / Spread / Equity (只在 sell_day 变化)
"""

import json
import os
import re
import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay  # 交易日偏移
import torch
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ============ 路径配置 ============
ARTIFACT_DIR = "artifacts"
DATA_DIR = os.path.join(ARTIFACT_DIR, "seq_data")
VALID_PT = os.path.join(DATA_DIR, "valid_seq.pt")
META_JSON = os.path.join(ARTIFACT_DIR, "meta.json")
MODEL_PATH = os.path.join(ARTIFACT_DIR, "transformer_rank_model.pth")
RESULT_DIR = os.path.join(ARTIFACT_DIR, "results")
os.makedirs(RESULT_DIR, exist_ok=True)

# ============ 导入训练时的模型类 ============
from Transformer_Training import TransformerForecast


# ============ 工具函数 ============
def parse_label_expr(expr: str):
    """
    解析 Ref($close, -f)/Ref($close, b) - 1
    返回: future_shift=f, past_shift=b  (单位：交易日数)
    """
    offs = re.findall(r"Ref\(\s*\$close\s*,\s*([-\d]+)\s*\)", expr)
    if len(offs) != 2:
        raise ValueError(f"无法解析 label_expr: {expr}")
    a, b = map(int, offs)
    future_shift = -a     # a=-3 -> future_shift=3
    past_shift = b
    if future_shift <= 0:
        raise ValueError(
            f"标签不是未来收益: {expr}. 应使用 Ref($close, -N)/Ref($close, 0) - 1 形式。"
        )
    return future_shift, past_shift


def compute_rankic(df: pd.DataFrame, date_col: str):
    """按日期分组计算 RankIC"""
    return (
        df.groupby(date_col)[["pred", "label"]]
          .apply(lambda g: g["pred"].corr(g["label"], method="spearman"))
    )


# ============ 评估函数 ============
def evaluate_model(model,
                   valid_loader,
                   label_expr: str,
                   codes: np.ndarray,
                   device="cuda" if torch.cuda.is_available() else "cpu",
                   topk=10,
                   clip_label: float = 0.25):
    model.to(device).eval()

    all_preds, all_labels, all_dates = [], [], []
    with torch.no_grad():
        for X, y, d_ns in valid_loader:
            X = X.to(device)
            preds = model(X).squeeze(-1).detach().cpu().numpy()
            all_preds.append(preds)
            all_labels.append(y.numpy())
            all_dates.append(d_ns.numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    dates_ns = np.concatenate(all_dates)

    # === 构建 DataFrame ===
    df = pd.DataFrame({
        "T": pd.to_datetime(dates_ns, unit="ns"),
        "code": codes,
        "pred": preds.astype(float),
        "label": labels.astype(float),
    })

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=["pred", "label", "T"], inplace=True)

    # === 对齐 ===
    future_shift, past_shift = parse_label_expr(label_expr)
    df["buy_day"] = df["T"] - BDay(past_shift)
    df["sell_day"] = df["T"] + BDay(future_shift)

    # === 裁剪 label ===
    if clip_label is not None:
        lo, hi = -abs(clip_label), abs(clip_label)
        clipped = ((df["label"] < lo) | (df["label"] > hi)).sum()
        df["label"] = df["label"].clip(lo, hi)
        print(f"⚠️ 已裁剪 {clipped} 个极端样本到区间 [{lo:.0%},{hi:.0%}]")

    # === RankIC 按决策日 ===
    ic_decision = compute_rankic(df, "buy_day")

    # === TopK / BottomK （按 buy_day 选股） ===
    sorted_df = df.sort_values(["buy_day", "pred"], ascending=[True, False])
    topk_picks = sorted_df.groupby("buy_day", group_keys=False).head(topk).copy()

    sorted_df_asc = df.sort_values(["buy_day", "pred"], ascending=[True, True])
    bottomk_picks = sorted_df_asc.groupby("buy_day", group_keys=False).head(topk).copy()

    # === 在 sell_day 一次性记账 ===
    topk_realized = topk_picks.groupby("sell_day")["label"].mean().sort_index()
    bottomk_realized = bottomk_picks.groupby("sell_day")["label"].mean().sort_index()

    common_idx = topk_realized.index.intersection(bottomk_realized.index)
    spread_realized = (topk_realized.loc[common_idx] - bottomk_realized.loc[common_idx]).dropna()

    # === Equity curve（只在卖出日变化） ===
    equity = (1 + topk_realized).cumprod()

    # === 保存结果 ===
    df.to_csv(os.path.join(RESULT_DIR, "valid_predictions_aligned.csv"), index=False)
    ic_decision.to_csv(os.path.join(RESULT_DIR, "rankic_by_decision_day.csv"))
    topk_realized.to_csv(os.path.join(RESULT_DIR, "topk_realized_by_sellday.csv"))
    bottomk_realized.to_csv(os.path.join(RESULT_DIR, "bottomk_realized_by_sellday.csv"))
    spread_realized.to_csv(os.path.join(RESULT_DIR, "spread_realized_by_sellday.csv"))
    equity.to_frame("equity").to_csv(os.path.join(RESULT_DIR, "equity_curve.csv"))

    # === 作图 ===
    plt.figure(figsize=(12, 4))
    ic_decision.plot()
    plt.axhline(0, ls="--")
    plt.title("Daily RankIC (by decision day)")
    plt.savefig(os.path.join(RESULT_DIR, "rankic_decision.png"))
    plt.close()

    plt.figure(figsize=(12, 4))
    equity.plot()
    plt.title(f"Equity Curve (Top{topk}, realized at sell_day)")
    plt.savefig(os.path.join(RESULT_DIR, "equity_curve.png"))
    plt.close()

    # === 汇总打印 ===
    print("\n==== 评估结果 ====")
    print(f"label_expr: {label_expr} -> buy=T-{past_shift}, sell=T+{future_shift}")
    print(f"RankIC mean={ic_decision.mean():.4f}, std={ic_decision.std():.4f}")
    print(f"Top{topk} 平均单笔累计收益: {topk_realized.mean():.4%}")
    print(f"Top{topk}-Bottom{topk} Spread 平均累计收益: {spread_realized.mean():.4%}")
    if len(equity):
        total_ret = equity.iloc[-1] - 1.0
        print(f"Equity total return: {total_ret:.2%} (只在 sell_day 结算)")


# ============ 主流程 ============
if __name__ == "__main__":
    with open(META_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)
    feat_dim = meta["feat_dim"]
    seq_len = meta["seq_len"]
    label_expr = meta.get("label_expr", "Ref($close, -1)/Ref($close, 0) - 1")

    payload = torch.load(VALID_PT, weights_only=False)
    X = torch.from_numpy(payload["X"]).float()
    y = torch.from_numpy(payload["y"]).float()
    dates_ns = torch.from_numpy(payload["dates_ns"])
    codes = payload.get("codes", np.array(["N/A"] * len(y), dtype=object))

    valid_ds = TensorDataset(X, y, dates_ns)
    valid_loader = DataLoader(valid_ds, batch_size=512, shuffle=False, num_workers=2)

    model = TransformerForecast(feat_dim=feat_dim, seq_len=seq_len)

    try:
        state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state)

    evaluate_model(model, valid_loader, label_expr, codes=codes)
