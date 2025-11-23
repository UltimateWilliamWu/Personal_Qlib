# -*- coding: utf-8 -*-
"""
回测对比：
1. backtest_return_weighted_with_atr   -> ATR% 止损 + 5% 止盈 + 5天超时
2. backtest_topk_only                 -> 仅 TopK 等权日切换（无止损止盈）
"""
import matplotlib.pyplot as plt
import os
from typing import Tuple, List, Dict, Any
import numpy as np
import pandas as pd
import joblib

import qlib
from qlib.contrib.data.handler import Alpha158
from qlib.data.dataset import DatasetH, DataHandlerLP
from qlib.data import D

# 指定中文字体，避免乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
# ========= 参数 =========
qlib_url = "C:\\Users\\22363\\.qlib\\qlib_data\\cn_data"
region = "cn"
MODEL_PATH = "results/lgb_model_CSI800_ltr.pkl"
label = ["Ref($close, -5)/$close - 1"]
instruments_para = "csi800"  # 先用 csi300 验证
start_date = "2025-01-01"
end_date = "2025-09-10"

TOPK = 10
ATR_N = 3.0  # 止损：n * ATR%
TAKE_PROFIT = 0.05  # 止盈：+5%
MAX_HOLD_DAYS = 5  # 最多持有5天
INIT_CAPITAL = 1_000_000


# ========= 工具 =========
def normalize_code(code: str) -> str:
    if isinstance(code, tuple):
        code = code[-1]
    if not isinstance(code, str):
        return code
    code = code.strip().upper()
    if code.startswith(("SH", "SZ")) and len(code) >= 8:
        return code
    if code.endswith(".SH"):
        return "SH" + code.replace(".SH", "")
    if code.endswith(".SZ"):
        return "SZ" + code.replace(".SZ", "")
    if code.isdigit() and len(code) == 6:
        return ("SH" if code.startswith("6") else "SZ") + code
    return code


def unify_index_instrument(mi: pd.MultiIndex) -> pd.MultiIndex:
    names = list(mi.names)
    inst_name = "instrument" if "instrument" in names else names[-1]
    codes = mi.get_level_values(inst_name)
    new_codes = [normalize_code(c) for c in codes]
    arrays = []
    for name in names:
        if name == inst_name:
            arrays.append(new_codes)
        else:
            arrays.append(mi.get_level_values(name).tolist())
    return pd.MultiIndex.from_arrays(arrays, names=names)


def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ 模型文件不存在：{model_path}")
    return joblib.load(model_path)


def compute_atr_pct(df_ohlc: pd.DataFrame, window: int = 14) -> pd.Series:
    """ATR% = ATR / prev_close"""

    def _grp(g: pd.DataFrame) -> pd.Series:
        high, low, close = g["high"], g["low"], g["close"]
        prev_close = close.shift(1)
        tr = pd.concat([
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(window, min_periods=1).mean()
        return atr / prev_close

    return df_ohlc.groupby(level="instrument", group_keys=False).apply(_grp)


# ========= 回测版本1：带 ATR% 止损/止盈 =========
def backtest_return_weighted_with_atr(dataset: DatasetH, model) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = dataset.prepare("valid", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    df = df.swaplevel(0, 1).sort_index()
    df.index = unify_index_instrument(df.index)
    scores = model.predict(df["feature"].astype("float32").values)
    sig_df = df[["label"]].copy()
    sig_df["score"] = scores

    # OHLC 数据
    instruments = sorted(set(sig_df.index.get_level_values("instrument")))
    ohlc = D.features(instruments, ["$open", "$high", "$low", "$close"],
                      start_time=start_date, end_time=end_date)
    ohlc = ohlc.swaplevel(0, 1).sort_index()
    ohlc.index = unify_index_instrument(ohlc.index)
    ohlc = ohlc.rename(columns={c: c.replace("$", "") for c in ohlc.columns})
    ohlc["ATR_PCT"] = compute_atr_pct(ohlc)

    trading_days = sorted(ohlc.index.get_level_values("datetime").unique())

    cash = INIT_CAPITAL
    positions: List[Dict[str, Any]] = []
    equity_curve = []
    trades = []

    for i, date in enumerate(trading_days):
        still_open = []
        for pos in positions:
            inst = pos["instrument"]
            entry_open = pos["entry_open"]
            notional = pos["notional"]
            entry_date = pos["entry_date"]

            if (date, inst) not in ohlc.index:
                still_open.append(pos)
                continue

            row = ohlc.loc[(date, inst)]
            open_t, high_t, low_t, close_t = row["open"], row["high"], row["low"], row["close"]

            high_ret = high_t / entry_open - 1.0
            low_ret = low_t / entry_open - 1.0
            close_ret = close_t / entry_open - 1.0

            prev_date = trading_days[i - 1] if i > 0 else None
            atr_pct_entry = None
            if prev_date and (prev_date, inst) in ohlc.index:
                atr_pct_entry = ohlc.loc[(prev_date, inst), "ATR_PCT"]

            stop_ret = - ATR_N * atr_pct_entry if pd.notna(atr_pct_entry) else None
            tp_ret = TAKE_PROFIT

            sell_flag, realized_ret, reason = False, None, None

            if stop_ret is not None and low_ret <= stop_ret:
                sell_flag, realized_ret, reason = True, stop_ret, "stop_loss"
            elif high_ret >= tp_ret:
                sell_flag, realized_ret, reason = True, tp_ret, "take_profit"
            elif date >= pos["expire_date"]:
                realized_ret = open_t / entry_open - 1.0
                sell_flag, reason = True, "timeout"

            if sell_flag:
                realized_val = notional * (1.0 + realized_ret)
                cash += realized_val
                trades.append({
                    "buy_date": entry_date,
                    "sell_date": date,
                    "instrument": inst,
                    "reason": reason,
                    "ret_pct": realized_ret,
                    "notional_in": notional,
                    "notional_out": realized_val
                })
            else:
                mtm_val = notional * (1.0 + close_ret)
                pos["last_value"] = mtm_val
                still_open.append(pos)
        positions = still_open

        # 新开仓
        if i > 0 and trading_days[i - 1] in sig_df.index.get_level_values("datetime"):
            prev_scores = sig_df.xs(trading_days[i - 1], level="datetime")["score"].sort_values(ascending=False).head(
                TOPK)
            candidates = [inst for inst in prev_scores.index if (date, inst) in ohlc.index]
            if candidates and cash > 0:
                per_pos_cash = cash / len(candidates)
                for inst in candidates:
                    open_t = ohlc.loc[(date, inst), "open"]
                    expire_idx = min(i + MAX_HOLD_DAYS - 1, len(trading_days) - 1)
                    expire_date = trading_days[expire_idx]
                    positions.append({
                        "instrument": inst,
                        "entry_date": date,
                        "entry_open": open_t,
                        "notional": per_pos_cash,
                        "expire_date": expire_date,
                        "last_value": per_pos_cash
                    })
                cash = 0.0

        open_val = sum(p.get("last_value", p["notional"]) for p in positions)
        equity = cash + open_val
        equity_curve.append((date, equity, cash, len(positions)))

    # 强平
    last_date = trading_days[-1]
    for pos in positions:
        inst = pos["instrument"]
        entry_open = pos["entry_open"]
        notional = pos["notional"]
        if (last_date, inst) in ohlc.index:
            close_last = ohlc.loc[(last_date, inst), "close"]
            realized_ret = close_last / entry_open - 1.0
        else:
            realized_ret = 0.0
        realized_val = notional * (1.0 + realized_ret)
        cash += realized_val
        trades.append({
            "buy_date": pos["entry_date"],
            "sell_date": last_date,
            "instrument": inst,
            "reason": "forced_end",
            "ret_pct": realized_ret,
            "notional_in": notional,
            "notional_out": realized_val
        })

    curve_df = pd.DataFrame(equity_curve, columns=["date", "equity", "cash", "open_positions"]).set_index("date")
    trades_df = pd.DataFrame(trades).sort_values(["buy_date", "instrument"]).reset_index(drop=True)

    return curve_df, trades_df


# ========= 回测版本2：仅 TopK 等权日切换 =========
def backtest_topk_only(dataset: DatasetH, model) -> pd.DataFrame:
    df = dataset.prepare("valid", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    df = df.swaplevel(0, 1).sort_index()
    df.index = unify_index_instrument(df.index)
    scores = model.predict(df["feature"].astype("float32").values)
    df["score"] = scores

    instruments = sorted(set(df.index.get_level_values("instrument")))
    ohlc = D.features(instruments, ["$open", "$close"],
                      start_time=start_date, end_time=end_date)
    ohlc = ohlc.swaplevel(0, 1).sort_index()
    ohlc.index = unify_index_instrument(ohlc.index)
    ohlc = ohlc.rename(columns={c: c.replace("$", "") for c in ohlc.columns})

    trading_days = sorted(ohlc.index.get_level_values("datetime").unique())
    capital = INIT_CAPITAL
    curve = []

    for i, date in enumerate(trading_days[:-1]):
        if date not in df.index.get_level_values("datetime"):
            curve.append((date, capital))
            continue
        scores_today = df.xs(date, level="datetime")["score"].sort_values(ascending=False).head(TOPK)
        if scores_today.empty:
            curve.append((date, capital))
            continue
        next_date = trading_days[i + 1]
        rets = []
        for inst in scores_today.index:
            if (date, inst) not in ohlc.index or (next_date, inst) not in ohlc.index:
                continue
            open_today = ohlc.loc[(date, inst), "open"]
            open_next = ohlc.loc[(next_date, inst), "open"]
            if np.isfinite(open_today) and np.isfinite(open_next):
                rets.append(open_next / open_today - 1)
        if rets:
            day_ret = np.mean(rets)
            capital *= (1 + day_ret)
        curve.append((date, capital))

    curve_df = pd.DataFrame(curve, columns=["date", "capital"]).set_index("date")
    return curve_df


def backtest_topk_only(dataset: DatasetH, model) -> pd.DataFrame:
    df = dataset.prepare("valid", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    df = df.swaplevel(0, 1).sort_index()
    df.index = unify_index_instrument(df.index)
    scores = model.predict(df["feature"].astype("float32").values)
    df["score"] = scores

    instruments = sorted(set(df.index.get_level_values("instrument")))
    ohlc = D.features(instruments, ["$open", "$close"],
                      start_time=start_date, end_time=end_date)
    ohlc = ohlc.swaplevel(0, 1).sort_index()
    ohlc.index = unify_index_instrument(ohlc.index)
    ohlc = ohlc.rename(columns={c: c.replace("$", "") for c in ohlc.columns})

    trading_days = sorted(ohlc.index.get_level_values("datetime").unique())
    capital = INIT_CAPITAL
    curve = []

    # ✅ 起点强制初始化
    curve.append((trading_days[0], capital))

    for i, date in enumerate(trading_days[:-1]):
        if date not in df.index.get_level_values("datetime"):
            curve.append((date, capital))
            continue
        scores_today = df.xs(date, level="datetime")["score"].sort_values(ascending=False).head(TOPK)
        if scores_today.empty:
            curve.append((date, capital))
            continue
        next_date = trading_days[i + 1]
        rets = []
        for inst in scores_today.index:
            if (date, inst) not in ohlc.index or (next_date, inst) not in ohlc.index:
                continue
            open_today = ohlc.loc[(date, inst), "open"]
            open_next = ohlc.loc[(next_date, inst), "open"]
            if np.isfinite(open_today) and np.isfinite(open_next):
                rets.append(open_next / open_today - 1)
        if rets:
            day_ret = np.mean(rets)
            capital *= (1 + day_ret)
        curve.append((next_date, capital))  # ✅ 注意用 next_date 作为时间戳

    curve_df = pd.DataFrame(curve, columns=["date", "capital"]).set_index("date")
    return curve_df


def normalize_curve(curve_df: pd.DataFrame, col: str = "capital") -> pd.DataFrame:
    """把资金曲线标准化为累计收益曲线，从 1.0 开始"""
    base = curve_df[col].iloc[0]
    curve_df = curve_df.copy()
    curve_df["return_curve"] = curve_df[col] / base
    return curve_df


def plot_equity_curves(curve_atr: pd.DataFrame, curve_topk: pd.DataFrame, save_only=True):
    """绘制资金曲线 & 累计收益曲线"""
    plt.figure(figsize=(12, 6))

    # --- 资金曲线 ---
    if "equity" in curve_atr.columns:
        plt.plot(curve_atr.index, curve_atr["equity"], label="ATR策略(资金曲线)")
    else:
        plt.plot(curve_atr.index, curve_atr["capital"], label="ATR策略(资金曲线)")
    plt.plot(curve_topk.index, curve_topk["capital"], label="TopK基准(资金曲线)")

    plt.title("资金曲线对比：ATR策略 vs TopK基准", fontsize=14)
    plt.xlabel("日期", fontsize=12)
    plt.ylabel("资金规模", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("equity_curves_capital.png", dpi=150)
    if not save_only:
        plt.show()
    plt.close()

    # --- 累计收益曲线 ---
    norm_atr = normalize_curve(curve_atr, col="equity" if "equity" in curve_atr.columns else "capital")
    norm_topk = normalize_curve(curve_topk, col="capital")

    plt.figure(figsize=(12, 6))
    plt.plot(norm_atr.index, norm_atr["return_curve"], label="ATR策略(累计收益)")
    plt.plot(norm_topk.index, norm_topk["return_curve"], label="TopK基准(累计收益)")

    plt.title("累计收益率曲线对比：ATR策略 vs TopK基准", fontsize=14)
    plt.xlabel("日期", fontsize=12)
    plt.ylabel("累计收益率 (起点=1.0)", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("equity_curves_return.png", dpi=150)
    if not save_only:
        plt.show()
    plt.close()

    print("📊 已生成对比图：equity_curves_capital.png (资金曲线) / equity_curves_return.png (累计收益)")


# ========= 主入口 =========
if __name__ == "__main__":
    qlib.init(provider_uri=qlib_url, region=region)

    model = load_model(MODEL_PATH)

    handler = Alpha158(
        start_time=start_date,
        end_time=end_date,
        instruments=instruments_para,
        fit_start_time=start_date,
        fit_end_time=end_date,
        label=label
    )
    handler.fetch()
    dataset = DatasetH(handler=handler, segments={"valid": (start_date, end_date)})

    # ATR 策略
    curve_atr, trades_atr = backtest_return_weighted_with_atr(dataset, model)
    curve_atr.to_csv("equity_curve_atr.csv")
    trades_atr.to_csv("trades_atr.csv", index=False)
    print("✅ ATR 策略完成")

    # TopK 策略
    curve_topk = backtest_topk_only(dataset, model)
    curve_topk.to_csv("equity_curve_topk.csv")
    print("✅ TopK 策略完成")
    plot_equity_curves(curve_atr, curve_topk, save_only=True)
