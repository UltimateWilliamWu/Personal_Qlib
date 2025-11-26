# -*- coding: utf-8 -*-
"""
Transformer_Predict.py
- 加载 Transformer 模型
- 输入指定日期 (T-1 的特征窗口)
- 输出预测分数 / 股票排序
"""

import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import os
from Transformer_Training import TransformerForecast

# ============ 配置 ============
ARTIFACT_DIR = "artifacts"
DATA_DIR = os.path.join(ARTIFACT_DIR, "seq_data")
META_JSON = os.path.join(ARTIFACT_DIR, "meta.json")
MODEL_PATH = os.path.join(ARTIFACT_DIR, "transformer_rank_model.pth")
RESULT_DIR = os.path.join(ARTIFACT_DIR, "results")
os.makedirs(RESULT_DIR, exist_ok=True)

# 🔑 在这里直接改日期即可
TARGET_DATE = "2025-09-17"  # 使用 T-1 日的数据，预测 T 日选股

# ============ 数据加载 ============
def load_seq_pt(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ 未找到文件: {path}")
    payload = torch.load(path, weights_only=False)
    X = torch.from_numpy(payload["X"])  # [N,T,F]
    codes = payload["codes"]  # 股票代码
    dates = payload["dates_ns"]  # 对应样本日期 (int64 ns)
    return TensorDataset(X, torch.from_numpy(dates)), codes


# ============ 预测函数 ============
def predict_model(model, loader, codes, target_date, device="cuda" if torch.cuda.is_available() else "cpu"):
    model.to(device)
    model.eval()

    all_preds, all_dates = [], []
    with torch.no_grad():
        for X, d in loader:
            X = X.to(device)
            preds = model(X).cpu().numpy()
            all_preds.append(preds)
            all_dates.append(d.numpy())

    preds = np.concatenate(all_preds)
    dates = np.concatenate(all_dates)

    df_pred = pd.DataFrame({
        "date": pd.to_datetime(dates),
        "code": codes,
        "pred": preds,
    })

    # 只保留目标日期
    df_pred = df_pred[df_pred["date"] == pd.to_datetime(target_date)]

    # 按预测分数排序，选 TopK 股票
    K = 10
    topk_df = df_pred.sort_values("pred", ascending=False).head(K)

    # 保存结果
    out_all = os.path.join(RESULT_DIR, f"predictions_{target_date}.csv")
    out_topk = os.path.join(RESULT_DIR, f"top{K}_stocks_{target_date}.csv")
    df_pred.to_csv(out_all, index=False)
    topk_df.to_csv(out_topk, index=False)
    print(f"✅ 预测结果已保存到 {out_all} 和 {out_topk}")

    print("\n==== 当日选股结果 ====")
    print(topk_df)


# ============ 主流程 ============
if __name__ == "__main__":
    # 读取 meta
    with open(META_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)
    feat_dim = meta["feat_dim"]
    seq_len = meta["seq_len"]

    # 数据 (必须先准备好 seq_TARGET_DATE.pt)
    pred_pt_path = os.path.join(DATA_DIR, f"seq_{TARGET_DATE}.pt")
    pred_ds, codes = load_seq_pt(pred_pt_path)
    pred_loader = DataLoader(pred_ds, batch_size=512, shuffle=False, num_workers=2)

    # 模型
    model = TransformerForecast(feat_dim=feat_dim, seq_len=seq_len)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))

    # 预测
    predict_model(model, pred_loader, codes, TARGET_DATE)
