# -*- coding: utf-8 -*-
"""
predict_from_Qlib_v2.py
- 实盘预测脚本 (方案A)
- 与训练保持一致，使用 DatasetH + DK_L 特征
- 加载 Transformer 模型推理，输出预测排序 & TopK
"""

import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

import qlib
from qlib.contrib.data.handler import Alpha158
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP

# ==== 路径配置 ====
ARTIFACT_DIR = "artifacts"
RESULT_DIR = os.path.join(ARTIFACT_DIR, "results")
META_JSON = os.path.join(ARTIFACT_DIR, "meta.json")
SCALER_JSON = os.path.join(ARTIFACT_DIR, "feature_scaler.json")
MODEL_PATH = os.path.join(ARTIFACT_DIR, "transformer_rank_model.pth")
os.makedirs(RESULT_DIR, exist_ok=True)

QLIB_URL = os.path.join("..", "..", "qlib_data", "cn_data")
REGION = "cn"
UNIVERSE = "csi800"

RAW_TARGET_DATE = "2025-09-11"   # 想要预测的买入日

TOPK = 10
BATCH_SIZE = 1024
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# === 从训练配置读取 ===
with open(META_JSON, "r", encoding="utf-8") as f:
    meta = json.load(f)
SEQ_LEN = meta["seq_len"]
FEAT_COLS = meta["feat_cols"]
FEAT_DIM = meta["feat_dim"]

# === 导入模型 ===
from Transformer_Training import TransformerForecast


# ============ 工具函数 ============
def get_cutoff_date(raw_date: str) -> str:
    """返回预测日T，以及截止日cutoff=T-1"""
    from qlib.data import D
    cal = D.calendar(start_time="2010-01-01", end_time=raw_date, freq="day")
    if len(cal) < 2:
        raise RuntimeError(f"❌ 日历不足，无法找到 {raw_date} 的前一交易日")
    T = str(cal[-1])[:10]
    cutoff = str(cal[-2])[:10]
    return T, cutoff


def build_windows(df_feat: pd.DataFrame, cutoff: str, seq_len: int):
    """按股票构造以 cutoff 结尾的滑窗"""
    X_list, codes = [], []
    for code, df_i in df_feat.groupby(level=1):
        df_i = df_i.xs(code, level=1, drop_level=False)
        if cutoff not in df_i.index.get_level_values(0):
            continue
        tail_i = df_i.loc[:cutoff].tail(seq_len)
        if len(tail_i) < seq_len:
            continue
        X_list.append(tail_i.values.astype("float32"))
        codes.append(str(code))
    if not X_list:
        return None, None
    return np.asarray(X_list, dtype="float32"), codes


# ============ 主流程 ============
if __name__ == "__main__":
    print("Initializing Qlib...")
    qlib.init(provider_uri=QLIB_URL, region=REGION)

    # 1) 确定日期
    T, cutoff = get_cutoff_date(RAW_TARGET_DATE)
    print(f"✅ 买入日 T={T} | 特征截止日 T-1={cutoff}")
    label = ["Ref($close, -1)/Ref($close, 1) - 1"]
    # 2) 初始化 handler & dataset
    handler = Alpha158(
        instruments=UNIVERSE,
        start_time="2010-01-01",
        end_time=T,
        fit_start_time="2010-01-01",
        fit_end_time=T,
        label=label,
    )
    handler.fetch()

    dataset = DatasetH(handler=handler, segments={
        "test": ("2010-01-01", T),
    })

    # 3) 获取 DK_L 特征（和训练一致）
    df_featL = dataset.prepare("test", col_set=["feature"], data_key=DataHandlerLP.DK_L)
    if df_featL.empty:
        raise RuntimeError(f"❌ 截止 {cutoff} 没有可用特征，请检查 qlib_data 是否覆盖")

    df_feat = df_featL.loc[:, pd.IndexSlice["feature", :]].copy()
    df_feat.columns = df_feat.columns.droplevel(0)

    # 4) 构造窗口
    X, codes = build_windows(df_feat, cutoff, SEQ_LEN)
    if X is None:
        raise RuntimeError(f"❌ 无法构建以 {cutoff} 结尾的 {SEQ_LEN} 天窗口")

    print(f"✅ 构建样本完成：股票数={len(codes)} | 窗口={X.shape}")

    # 5) 推理
    ds = TensorDataset(torch.from_numpy(X))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

    model = TransformerForecast(feat_dim=FEAT_DIM, seq_len=SEQ_LEN)
    state = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.to(DEVICE).eval()

    preds = []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(DEVICE)
            preds.append(model(xb).detach().cpu().numpy())
    preds = np.concatenate(preds)

    # 6) 保存结果
    df_out = pd.DataFrame({
        "date": pd.Timestamp(T),
        "code": codes,
        "pred": preds.astype("float32"),
    }).sort_values("pred", ascending=False)

    out_all = os.path.join(RESULT_DIR, f"predictions_{T}.csv")
    out_topk = os.path.join(RESULT_DIR, f"top{TOPK}_stocks_{T}.csv")
    df_out.to_csv(out_all, index=False)
    df_out.head(TOPK).to_csv(out_topk, index=False)

    print(f"✅ 预测完成：保存到\n  {out_all}\n  {out_topk}")
    print("\n==== TopK 预览 ====")
    print(df_out.head(TOPK).to_string(index=False))
