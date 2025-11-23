# -*- coding: utf-8 -*-
"""
Transformer_Training.py
- 使用 Transformer 模型
- LambdaRank 风格的排序损失 (近似 ΔNDCG 加权)
- 训练逻辑：截止到 T 的特征窗口预测 (T-1 -> T+1 收益) 的排序
- 逐日分组训练与评估，避免跨天混批
"""

import os
import json
import math
import random
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ============ 路径配置 ============
ARTIFACT_DIR = "artifacts"
DATA_DIR = os.path.join(ARTIFACT_DIR, "seq_data")
TRAIN_PT = os.path.join(DATA_DIR, "train_seq.pt")
VALID_PT = os.path.join(DATA_DIR, "valid_seq.pt")
META_JSON = os.path.join(ARTIFACT_DIR, "meta.json")
MODEL_PATH = os.path.join(ARTIFACT_DIR, "transformer_rank_model.pth")

# ============ 训练超参/策略 ============
EPOCHS = 30
BATCH_SAMPLING = "oneday"  # 'oneday' 固定逐日；如需回退可改为 'vanilla'
TOPK_EVAL = 10
SEED = 42
USE_AMP = True  # CUDA 下开启混合精度
LR = 3e-4
WEIGHT_DECAY = 1e-4
CLIP_GRAD_NORM = 1.0
PATIENCE = 5  # 早停
LABEL_MODE = "raw"   # 'raw' | 'clip' | 'rank'
LABEL_CLIP = (-0.2, 0.2)  # 仅在 LABEL_MODE='clip' 时生效


# ============ 工具函数 ============
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_ymd_int64(dates_ns: np.ndarray) -> np.ndarray:
    # dates_ns 是 int64 ns; 转为 YYYYMMDD 整数，作为稳健的逐日分组键
    dt = pd.to_datetime(dates_ns)
    return dt.strftime("%Y%m%d").astype(np.int64).values


def spearmanr_safe(preds: np.ndarray, labels: np.ndarray) -> float:
    # 用秩变换 + 皮尔逊，避免 SciPy 依赖 & 常量数组导致 nan
    a = pd.Series(preds).rank(method="average")
    b = pd.Series(labels).rank(method="average")
    if a.nunique() < 2 or b.nunique() < 2:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def dcg_at_k(gains: np.ndarray, k: int) -> float:
    if k <= 0:
        return 0.0
    gains = gains[:k]
    discounts = 1.0 / np.log2(np.arange(2, 2 + len(gains)))
    return float(np.sum(gains * discounts))


def ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    """基于非负增益的 NDCG@K（负收益记为0增益）"""
    rel = np.clip(y_true, a_min=0.0, a_max=None)
    order_pred = np.argsort(-y_pred)
    gains_pred = rel[order_pred]
    dcg = dcg_at_k(gains_pred, k)

    order_true = np.argsort(-rel)
    idcg = dcg_at_k(rel[order_true], k)
    if idcg <= 0:
        return np.nan
    return dcg / idcg


def transform_labels_for_loss(y: torch.Tensor) -> torch.Tensor:
    if LABEL_MODE == "raw":
        return y
    elif LABEL_MODE == "clip":
        lo, hi = LABEL_CLIP
        return torch.clamp(y, min=lo, max=hi)
    elif LABEL_MODE == "rank":
        # 转为[0,1]分位（逐日会调用），避免极值主导
        ranks = torch.argsort(torch.argsort(y))
        return ranks.float() / (len(y) - 1 + 1e-9)
    else:
        return y


# ============ 模型定义 ============
class TransformerForecast(nn.Module):
    def __init__(self, feat_dim: int, seq_len: int, d_model=128,
                 nhead=4, num_layers=2, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(feat_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.input_proj(x)   # [B, T, d_model]
        x = self.encoder(x)      # [B, T, d_model]
        x = x[:, -1, :]          # 取最后一个时间步
        return self.fc_out(x).squeeze(-1)  # [B]


# ============ LambdaRank 风格 Loss（ΔNDCG 近似加权） ============
def lambda_rank_loss(preds: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    单日版本：preds/labels 为同一交易日的所有股票
    近似 ΔNDCG 权重：用“预测名次”折扣差 * “真实增益差”，并对 IDCG 归一化
    """
    device = preds.device
    if labels.numel() < 2:
        return torch.tensor(0.0, device=device)

    # 标签可选变换（截尾/分位），缓解极端值；仅影响损失，不改变评估
    y = transform_labels_for_loss(labels)

    # 真实增益（非负），可用 2^rel-1，这里用 clamp>=0 即可
    gain = torch.clamp(y, min=0.0)

    # 计算 IDCG（按真实增益从高到低）
    order_true = torch.argsort(gain, descending=True)
    discounts_true = 1.0 / torch.log2(torch.arange(2, 2 + len(gain), device=device).float())
    ideal_dcg = torch.sum(gain[order_true] * discounts_true)
    if ideal_dcg.item() <= 0:
        return torch.tensor(0.0, device=device)

    # 基于预测分数的名次位置（越大名次越靠前）
    order_pred = torch.argsort(preds, descending=True)
    pos = torch.empty_like(order_pred)
    pos[order_pred] = torch.arange(len(preds), device=device)
    # 对应的折扣（预测位置决定的折扣）
    discounts_pred = 1.0 / torch.log2(pos.float() + 2.0)  # [n]

    # 两两有序对（只关注 y_i > y_j）
    diff_p = preds.unsqueeze(1) - preds.unsqueeze(0)        # [n,n]
    diff_y = y.unsqueeze(1) - y.unsqueeze(0)                # [n,n]
    pair_mask = diff_y > 0

    if pair_mask.sum().item() == 0:
        return torch.tensor(0.0, device=device)

    # ΔNDCG 近似权重：|Δgain| * |Δdiscount(pred)| / IDCG
    # 这里 Δdiscount 用预测位置的折扣差，近似交换造成的 NDCG 变化
    delta_gain = torch.abs(gain.unsqueeze(1) - gain.unsqueeze(0))
    delta_disc = torch.abs(discounts_pred.unsqueeze(1) - discounts_pred.unsqueeze(0))
    delta_ndcg = (delta_gain * delta_disc) / (ideal_dcg + 1e-12)

    # pairwise logistic loss：log(1 + exp(-(s)*(p_i - p_j)))，s=1（因为只取 y_i>y_j）
    loss_mat = torch.log1p(torch.exp(-diff_p))
    loss = (loss_mat * delta_ndcg)[pair_mask].mean()
    return loss


# ============ 数据加载 ============
class SeqDataset(Dataset):
    def __init__(self, path: str):
        payload = torch.load(path, weights_only=False)
        self.X = torch.from_numpy(payload["X"]).float()            # [N,T,F]
        self.y = torch.from_numpy(payload["y"]).float()            # [N]
        # dates 用 YYYYMMDD 整数，稳健分组
        self.dates_ymd = torch.from_numpy(to_ymd_int64(payload["dates_ns"])).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx], self.dates_ymd[idx]


class OneDayBatchSampler(Sampler[List[int]]):
    """逐日打包：一个 batch = 某一天的所有股票"""
    def __init__(self, dates_ymd: torch.Tensor, shuffle_days: bool = True):
        self.dates_np = dates_ymd.cpu().numpy().astype(np.int64)
        self.shuffle_days = shuffle_days
        self.day_to_indices: Dict[int, List[int]] = {}
        for i, d in enumerate(self.dates_np):
            self.day_to_indices.setdefault(int(d), []).append(i)
        self.days = list(self.day_to_indices.keys())

    def __len__(self):
        return len(self.days)

    def __iter__(self):
        days = self.days.copy()
        if self.shuffle_days:
            random.shuffle(days)
        for d in days:
            yield self.day_to_indices[d]


# ============ 逐日评估 ============
@torch.no_grad()
def evaluate_daily(model: nn.Module, loader: DataLoader, device: str, topk: int = TOPK_EVAL) -> Dict[str, float]:
    model.eval()
    daily_rankic: List[float] = []
    daily_ndcg: List[float] = []
    daily_topk_ret: List[float] = []

    all_preds = []
    all_labels = []

    for batch in loader:
        X, y, dates = batch
        X = X.to(device)
        y = y.cpu().numpy()  # 保存原始收益用于评估
        preds = model(X).detach().cpu().numpy()

        # 逐日（一个 batch 就是一日）
        rankic = spearmanr_safe(preds, y)
        ndcg_k = ndcg_at_k(y_true=y, y_pred=preds, k=min(topk, len(y)))
        order = np.argsort(-preds)
        topk_idx = order[:min(topk, len(y))]
        topk_ret = float(np.mean(y[topk_idx])) if len(topk_idx) > 0 else np.nan

        daily_rankic.append(rankic)
        daily_ndcg.append(ndcg_k)
        daily_topk_ret.append(topk_ret)

        all_preds.append(preds)
        all_labels.append(y)

    # 汇总
    all_preds = np.concatenate(all_preds) if len(all_preds) else np.array([])
    all_labels = np.concatenate(all_labels) if len(all_labels) else np.array([])
    global_rankic = spearmanr_safe(all_preds, all_labels) if len(all_preds) else np.nan

    def nanmean(x):  # 忽略全空的情况
        arr = np.array(x, dtype=float)
        return float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan")

    return {
        "RankIC_daily": nanmean(daily_rankic),
        "NDCG@K_daily": nanmean(daily_ndcg),
        "TopKRet_daily": nanmean(daily_topk_ret),
        "RankIC_global": global_rankic,
    }


# ============ 训练循环 ============
def train_model(model: nn.Module,
                train_loader: DataLoader,
                valid_loader: DataLoader,
                epochs: int = EPOCHS,
                lr: float = LR,
                device: str = "cuda" if torch.cuda.is_available() else "cpu"):

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
                                                           factor=0.5, patience=2, verbose=True)
    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and device.startswith("cuda")))

    class EarlyStopping:
        def __init__(self, patience: int = 5):
            self.best = float("inf")
            self.patience = patience
            self.bad = 0

        def step(self, metric: float) -> bool:
            if metric < self.best - 1e-8:
                self.best = metric
                self.bad = 0
                return False
            else:
                self.bad += 1
                return self.bad >= self.patience

    earlystop = EarlyStopping(PATIENCE)

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        # ===== Train =====
        model.train()
        total_loss = 0.0
        total_count = 0

        for X, y, dates in train_loader:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                with torch.cuda.amp.autocast(True):
                    preds = model(X)
                    # 此时 batch 是“一天”的所有股票，直接单日损失
                    loss = lambda_rank_loss(preds, y)
                scaler.scale(loss).backward()
                if CLIP_GRAD_NORM is not None and CLIP_GRAD_NORM > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                preds = model(X)
                loss = lambda_rank_loss(preds, y)
                loss.backward()
                if CLIP_GRAD_NORM is not None and CLIP_GRAD_NORM > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
                optimizer.step()

            bs = X.size(0)
            total_loss += loss.item() * bs
            total_count += bs

        train_loss = total_loss / max(1, total_count)

        # ===== Valid =====
        model.eval()
        total_loss = 0.0
        total_count = 0
        with torch.no_grad():
            for X, y, dates in valid_loader:
                X = X.to(device)
                y = y.to(device)
                preds = model(X)
                loss = lambda_rank_loss(preds, y)
                bs = X.size(0)
                total_loss += loss.item() * bs
                total_count += bs

        val_loss = total_loss / max(1, total_count)
        scheduler.step(val_loss)

        # 逐日评估
        val_metrics = evaluate_daily(model, valid_loader, device, topk=TOPK_EVAL)

        print(
            f"[Epoch {epoch:02d}] "
            f"TrainLoss={train_loss:.6f} | ValLoss={val_loss:.6f} | "
            f"RankIC(daily)={val_metrics['RankIC_daily']:.4f} | "
            f"NDCG@{TOPK_EVAL}(daily)={val_metrics['NDCG@K_daily']:.4f} | "
            f"Top{TOPK_EVAL}Ret(daily)={val_metrics['TopKRet_daily']:.4f} | "
            f"RankIC(global)={val_metrics['RankIC_global']:.4f}"
        )

        # 保存最优
        if val_loss < best_val_loss - 1e-8:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"✅ Saved best model to {MODEL_PATH}")

        # 早停
        if earlystop.step(val_loss):
            print(f"⏹ Early stopping at epoch {epoch} (best ValLoss={best_val_loss:.6f})")
            break


# ============ 主流程 ============
if __name__ == "__main__":
    set_seed(SEED)

    with open(META_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)
    feat_dim = meta["feat_dim"]
    seq_len = meta["seq_len"]

    train_ds = SeqDataset(TRAIN_PT)
    valid_ds = SeqDataset(VALID_PT)

    # 逐日 batch 采样器：一个 batch = 某一日的全部股票
    if BATCH_SAMPLING == "oneday":
        train_bs = OneDayBatchSampler(train_ds.dates_ymd, shuffle_days=True)
        valid_bs = OneDayBatchSampler(valid_ds.dates_ymd, shuffle_days=False)
        train_loader = DataLoader(train_ds, batch_sampler=train_bs, num_workers=2, pin_memory=True)
        valid_loader = DataLoader(valid_ds, batch_sampler=valid_bs, num_workers=2, pin_memory=True)
        print(f"Train days: {len(train_bs)} | Valid days: {len(valid_bs)}")
    else:
        # 回退方案：不建议，可能跨天混批
        train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=2, pin_memory=True)
        valid_loader = DataLoader(valid_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

    model = TransformerForecast(feat_dim=feat_dim, seq_len=seq_len)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_model(model, train_loader, valid_loader, epochs=EPOCHS, lr=LR, device=device)
