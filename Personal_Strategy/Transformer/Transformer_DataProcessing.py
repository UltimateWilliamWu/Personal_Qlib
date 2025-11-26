# -*- coding: utf-8 -*-
"""
data_preprocessing.py
- 使用 Qlib Alpha158 特征
- z-score 标准化（保存 scaler）
- 构造序列样本 [SEQ_LEN, feat_dim] 的 train / valid
- 保存为 .pt 供 train/validate/infer 使用

注意：
- 特征取 DataHandlerLP.DK_L（学习态，Alpha158 已做标准流程）
- 标签取 DataHandlerLP.DK_R（原始标签，不做任何处理）
- dates 存 T（标签索引日），不再 shift
- 股票池使用 CSI800 全集（不按当期成分过滤）
"""

import os
import json
from typing import Tuple, Dict, Union, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import qlib
from qlib.contrib.data.handler import Alpha158
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP

# ============ 配置 ============
# 交易逻辑：T-1 收盘买入，T+1 收盘卖出
# 对应标签（以 T 为索引）：Ref($close, -1)/Ref($close, 1) - 1
label = ["Ref($close, -3)/Ref($close, 0) - 1"]

QLIB_URL = os.path.join("..", "..", "qlib_data", "cn_data")
REGION = "cn"
INSTRUMENTS = "csi800"  # 使用全集，不区分当期成分

TRAIN_START = "2020-01-01"
TRAIN_END = "2025-06-01"
VALID_START = "2025-06-02"
VALID_END = "2025-09-19"

SEQ_LEN = 20

# 输出目录
ARTIFACT_DIR = "artifacts"
DATA_DIR = os.path.join(ARTIFACT_DIR, "seq_data")
SCALER_JSON = os.path.join(ARTIFACT_DIR, "feature_scaler.json")
TRAIN_PT = os.path.join(DATA_DIR, "train_seq.pt")
VALID_PT = os.path.join(DATA_DIR, "valid_seq.pt")
META_JSON = os.path.join(ARTIFACT_DIR, "meta.json")


# ============ 序列数据集 ============
class SeqDataset(Dataset):
    """
    将 MultiIndex[(date, instrument)] 的特征表 -> (seq_len, feat_dim) 滑窗序列
    y: 与 Qlib 标签在 T 对齐，语义为 (T+1 close / T-1 close - 1)
    dates: 保存标签索引日期 T（不 shift）
    """

    def __init__(self, df_feat: pd.DataFrame, df_label: pd.Series,
                 seq_len: int, scaler: Dict = None, fit_scaler: bool = False):
        super().__init__()

        # label 统一为 Series
        if isinstance(df_label, pd.DataFrame) and df_label.shape[1] == 1:
            df_label = df_label.iloc[:, 0]

        # 基本清洗与排序
        df_feat = df_feat.copy().fillna(0.0)
        df_label = df_label.copy()
        df_feat.sort_index(inplace=True)
        df_label.sort_index(inplace=True)

        self.seq_len = seq_len
        self.feat_cols = df_feat.columns.tolist()

        # ===== Z-score（对特征再做一次全局zscore，如不需要可注释掉） =====
        if scaler is None:
            scaler = {}
        if fit_scaler:
            mean = df_feat.mean().astype("float32").to_dict()
            std = df_feat.std(ddof=0).replace(0, 1.0).astype("float32").to_dict()
            scaler["mean"] = mean
            scaler["std"] = std
        self.scaler = scaler

        if "mean" in scaler and "std" in scaler:
            mean = pd.Series(scaler["mean"])
            std = pd.Series(scaler["std"]).replace(0, 1.0)
            df_feat = (df_feat - mean) / std
            df_feat = df_feat.replace([np.inf, -np.inf], 0.0).fillna(0.0)

        X_list, y_list, date_list, code_list = [], [], [], []

        # 按股票分组滑窗
        for ins, df_i in df_feat.groupby(level=1):
            df_i = df_i.copy()

            # 取该股票的标签（来自 DK_R，原始未处理）
            try:
                y_i = df_label.xs(ins, level=1, drop_level=False).copy()
            except KeyError:
                continue

            # 仅保留两者共有索引（确保 T-1/T/T+1 都存在才会在 handler 里生成标签）
            idx_common = df_i.index.intersection(y_i.index)
            if len(idx_common) < seq_len:
                continue

            df_i = df_i.loc[idx_common]
            y_i = y_i.loc[idx_common]

            dates = df_i.index.get_level_values(0).values  # 这是 T
            feat_vals = df_i.values.astype("float32")
            y_vals = y_i.values.astype("float32")

            # 滑窗
            for t in range(seq_len - 1, len(dates)):
                X_list.append(feat_vals[t - seq_len + 1: t + 1])
                y_list.append(y_vals[t])
                date_list.append(pd.Timestamp(dates[t]))  # ✅ 保存为 T，与 y 对齐
                code_list.append(ins)

        self.X = np.asarray(X_list, dtype="float32")
        self.y = np.asarray(y_list, dtype="float32")
        self.dates = np.asarray(date_list)
        self.codes = np.asarray(code_list)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]),
            torch.from_numpy(self.y[idx]),
            self.dates[idx],
            self.codes[idx],
        )


def prepare_seq_dataset(dataset: DatasetH,
                        segment: Union[str, Tuple[str, str]],
                        seq_len: int,
                        scaler: Dict = None,
                        fit_scaler: bool = False) -> Tuple[SeqDataset, Dict]:
    """
    特征：DK_L（学习态，Alpha158 的标准特征流程）
    标签：DK_R（原始标签，绝不再做任何标准化/排名/截尾）
    """
    # 特征（学习态）
    df_featL = dataset.prepare(segment, col_set=["feature"], data_key=DataHandlerLP.DK_L)
    df_feat = df_featL.loc[:, pd.IndexSlice["feature", :]].copy()
    df_feat.columns = df_feat.columns.droplevel(0)

    # 标签（原始）
    df_labelR = dataset.prepare(segment, col_set=["label"], data_key=DataHandlerLP.DK_R)
    if isinstance(df_labelR, pd.DataFrame) and df_labelR.shape[1] == 1:
        df_label = df_labelR.iloc[:, 0]
    else:
        # 兼容处理：若为 Series 或单列 DF 之外的格式，尽量转成 Series
        df_label = df_labelR.copy()
        if isinstance(df_label, pd.DataFrame):
            # 取第一列
            df_label = df_label.iloc[:, 0]

    ds = SeqDataset(df_feat=df_feat, df_label=df_label,
                    seq_len=seq_len, scaler=scaler, fit_scaler=fit_scaler)
    return ds, ds.scaler


# ============ 保存 ============
def save_seq_pt(path: str, ds: SeqDataset, segment_name: str, instruments: str, seq_len: int):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dates_ns = pd.to_datetime(ds.dates).astype("datetime64[ns]").view("int64")
    payload = {
        "X": ds.X,
        "y": ds.y,
        "dates_ns": dates_ns,  # 保存 T（标签索引日）
        "codes": ds.codes,
        "feat_cols": ds.feat_cols,
        "segment": segment_name,
        "instruments": instruments,
        "seq_len": seq_len,
        "num_samples": int(len(ds)),
        "feat_dim": int(ds.X.shape[-1]) if len(ds.X) else 0,
    }
    torch.save(payload, path, pickle_protocol=4)
    print(f"✅ Saved: {path} | samples={payload['num_samples']} | shape={ds.X.shape if len(ds.X) else (0, 0, 0)}")


def save_scaler_json(path: str, scaler: Dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(scaler, f)
    print(f"✅ Saved scaler: {path}")


def save_meta_json(path: str, feat_cols: List[str]):
    meta = {
        "feat_dim": len(feat_cols),
        "feat_cols": feat_cols,
        "seq_len": SEQ_LEN,
        "qlib_region": REGION,
        "instruments": INSTRUMENTS,
        "train_range": [TRAIN_START, TRAIN_END],
        "valid_range": [VALID_START, VALID_END],
        "label_expr": label[0],
        "label_semantics": "T-1收盘买入，T+1收盘卖出（dates 保存为 T；CSI800 全集）",
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"✅ Saved meta: {path}")


# ============ 主流程 ============
if __name__ == "__main__":
    print("Initializing Qlib...")
    qlib.init(provider_uri=QLIB_URL, region=REGION)

    handler = Alpha158(
        start_time=TRAIN_START,
        end_time=VALID_END,
        instruments=INSTRUMENTS,
        fit_start_time=TRAIN_START,
        fit_end_time=TRAIN_END,
        label=label,
    )
    handler.fetch()

    dataset = DatasetH(handler=handler, segments={
        "train": (TRAIN_START, TRAIN_END),
        "valid": (VALID_START, VALID_END),
    })

    print("[prepare] building train sequences...")
    train_ds, scaler = prepare_seq_dataset(dataset, "train", SEQ_LEN,
                                           scaler=None, fit_scaler=True)

    print("[prepare] building valid sequences...")
    valid_ds, _ = prepare_seq_dataset(dataset, "valid", SEQ_LEN,
                                      scaler=scaler, fit_scaler=False)

    # 特征列
    df_feat_only = dataset.prepare("train", col_set=["feature"], data_key=DataHandlerLP.DK_L)
    feat_cols = df_feat_only.loc[:, pd.IndexSlice["feature", :]].columns.droplevel(0).tolist()

    # 保存
    os.makedirs(DATA_DIR, exist_ok=True)
    save_scaler_json(SCALER_JSON, scaler)
    save_seq_pt(TRAIN_PT, train_ds, "train", INSTRUMENTS, SEQ_LEN)
    save_seq_pt(VALID_PT, valid_ds, "valid", INSTRUMENTS, SEQ_LEN)
    save_meta_json(META_JSON, feat_cols)

    print("\n==== Summary ====")
    print(f"Train: X={train_ds.X.shape}, y={train_ds.y.shape}")
    print(f"Valid: X={valid_ds.X.shape}, y={valid_ds.y.shape}")
    print(f"Scaler: {SCALER_JSON}")
    print(f"Meta:   {META_JSON}")
    print(f"Data:   {TRAIN_PT} | {VALID_PT}")