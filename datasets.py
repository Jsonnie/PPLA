import os
import ast
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def l2_normalize_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norm, eps)).astype(np.float32)


def load_microlens(data_dir="/root/autodl-tmp/PPLA_datasets/MicroLens-100K",
                   cache_path="/root/autodl-tmp/PPLA_code/cache/microlens.pt",
                   max_seq_len=50):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if os.path.exists(cache_path):
        return torch.load(cache_path, weights_only=False)

    pairs = pd.read_csv(os.path.join(data_dir, "MicroLens-100k_pairs.csv"))
    pairs = pairs.sort_values(["user", "timestamp"], kind="mergesort")

    # 1-indexed item IDs (1..19738) -> 1..N (0 reserved for padding)
    num_items = int(pairs["item"].max())
    num_users = int(pairs["user"].max())

    img = l2_normalize_np(np.load(os.path.join(data_dir, "MicroLens-100k_image_features_CLIPRN50.npy")))
    txt = l2_normalize_np(np.load(os.path.join(data_dir, "MicroLens-100k_title_en_text_features_BgeM3.npy")))
    vid = l2_normalize_np(np.load(os.path.join(data_dir, "MicroLens-100k_video_features_VideoMAE.npy")))

    # Pad row 0 for padding token
    def pad0(arr):
        out = np.zeros((arr.shape[0] + 1, arr.shape[1]), dtype=np.float32)
        out[1:] = arr
        return torch.from_numpy(out)

    modalities = {"image": pad0(img), "text": pad0(txt), "video": pad0(vid)}

    # Build chronological LOO sequences
    grouped = pairs.groupby("user", sort=False)["item"].apply(list)
    train_seqs, val_targets, test_targets, user_ids = [], [], [], []
    for uid, seq in grouped.items():
        if len(seq) < 3:
            continue
        user_ids.append(int(uid))
        train_seqs.append(seq[:-2][-max_seq_len:])
        val_targets.append(int(seq[-2]))
        test_targets.append(int(seq[-1]))

    # Optional tags for linear-probe semantic evaluation
    tags_path = os.path.join(data_dir, "tags_to_summary.csv")
    item_labels = np.full(num_items + 1, -1, dtype=np.int64)
    if os.path.exists(tags_path):
        try:
            tdf = pd.read_csv(tags_path)
            if tdf.shape[1] >= 2:
                col_id, col_tag = tdf.columns[0], tdf.columns[1]
                top_tags = tdf[col_tag].value_counts().head(20).index.tolist()
                tag2id = {t: i for i, t in enumerate(top_tags)}
                for _, row in tdf.iterrows():
                    try:
                        iid = int(row[col_id])
                        if 1 <= iid <= num_items and row[col_tag] in tag2id:
                            item_labels[iid] = tag2id[row[col_tag]]
                    except Exception:
                        pass
        except Exception:
            pass

    data = {
        "name": "MicroLens-100K",
        "num_users": num_users,
        "num_items": num_items,
        "user_ids": user_ids,
        "train_seqs": train_seqs,
        "val_targets": val_targets,
        "test_targets": test_targets,
        "modalities": modalities,
        "item_labels": torch.from_numpy(item_labels),
        "max_seq_len": max_seq_len,
    }
    torch.save(data, cache_path)
    return data


def load_kuairec(data_dir="/root/autodl-tmp/PPLA_datasets/KuaiRec/parquet",
                 cache_path="/root/autodl-tmp/PPLA_code/cache/kuairec_large.pt",
                 watch_ratio_thr=2.0,
                 max_seq_len=200):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if os.path.exists(cache_path):
        return torch.load(cache_path, weights_only=False)

    df = pd.read_parquet(
        os.path.join(data_dir, "interactions_big/train/0000.parquet"),
        columns=["user_id", "video_id", "timestamp", "watch_ratio"],
    )
    df["user_id"] = pd.to_numeric(df["user_id"], errors="coerce")
    df["video_id"] = pd.to_numeric(df["video_id"], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df["watch_ratio"] = pd.to_numeric(df["watch_ratio"], errors="coerce")
    df = df.dropna()
    df = df[df["watch_ratio"] >= watch_ratio_thr].copy()
    df["user_id"] = df["user_id"].astype(np.int64)
    df["video_id"] = df["video_id"].astype(np.int64)
    df = df.sort_values(["user_id", "timestamp"], kind="mergesort")

    # Remap item IDs to 1..num_items (0 = padding)
    uniq_items = np.sort(df["video_id"].unique())
    item2idx = {int(v): i + 1 for i, v in enumerate(uniq_items)}
    num_items = len(uniq_items)

    uniq_users = np.sort(df["user_id"].unique())
    user2idx = {int(u): i + 1 for i, u in enumerate(uniq_users)}
    num_users = len(uniq_users)

    df["u_idx"] = df["user_id"].map(user2idx)
    df["i_idx"] = df["video_id"].map(item2idx)

    # Item categories (multi-hot) + primary category label
    cat_df = pd.read_parquet(os.path.join(data_dir, "item_categories/train/0000.parquet"))
    cat_df["video_id"] = pd.to_numeric(cat_df["video_id"], errors="coerce").fillna(-1).astype(np.int64)
    cat_feat = np.zeros((num_items + 1, 32), dtype=np.float32)
    item_labels = np.full(num_items + 1, -1, dtype=np.int64)
    for _, row in cat_df.iterrows():
        vid = int(row["video_id"])
        if vid not in item2idx:
            continue
        idx = item2idx[vid]
        raw = row["feat"]
        try:
            cats = ast.literal_eval(raw) if isinstance(raw, str) else list(raw)
        except Exception:
            cats = []
        for c in cats:
            c_int = int(c)
            if 0 <= c_int < 32:
                cat_feat[idx, c_int] = 1.0
        if len(cats) > 0:
            item_labels[idx] = int(cats[0]) % 32
    cat_feat[1:] = l2_normalize_np(cat_feat[1:])

    # Item daily features (aggregated mean numeric video stats)
    daily_df = pd.read_parquet(os.path.join(data_dir, "item_daily_features/train/0000.parquet"))
    daily_df["video_id"] = pd.to_numeric(daily_df["video_id"], errors="coerce").fillna(-1).astype(np.int64)
    num_cols = [c for c in daily_df.columns if c not in ("video_id", "date", "upload_dt", "upload_type", "video_type", "music_type", "source_row", "item_id", "dataset_source", "synthetic")]
    for c in num_cols:
        daily_df[c] = pd.to_numeric(daily_df[c], errors="coerce")
    valid_cols = [c for c in num_cols if daily_df[c].notna().sum() > 1000][:32]
    agg = daily_df.groupby("video_id")[valid_cols].mean().fillna(0.0)
    stat_feat = np.zeros((num_items + 1, len(valid_cols)), dtype=np.float32)
    for vid, row in agg.iterrows():
        if int(vid) in item2idx:
            stat_feat[item2idx[int(vid)]] = np.sign(row.values) * np.log1p(np.abs(row.values))
    # Standardize and L2 normalize
    mean = stat_feat[1:].mean(axis=0, keepdims=True)
    std = stat_feat[1:].std(axis=0, keepdims=True) + 1e-6
    stat_feat[1:] = l2_normalize_np((stat_feat[1:] - mean) / std)

    modalities = {
        "category": torch.from_numpy(cat_feat),
        "stats": torch.from_numpy(stat_feat),
    }

    grouped = df.groupby("u_idx", sort=False)["i_idx"].apply(list)
    train_seqs, val_targets, test_targets, user_ids = [], [], [], []
    for uid, seq in grouped.items():
        if len(seq) < 5:
            continue
        user_ids.append(int(uid))
        train_seqs.append(seq[:-2][-max_seq_len:])
        val_targets.append(int(seq[-2]))
        test_targets.append(int(seq[-1]))

    data = {
        "name": "KuaiRec",
        "num_users": num_users,
        "num_items": num_items,
        "user_ids": user_ids,
        "train_seqs": train_seqs,
        "val_targets": val_targets,
        "test_targets": test_targets,
        "modalities": modalities,
        "item_labels": torch.from_numpy(item_labels),
        "max_seq_len": max_seq_len,
    }
    torch.save(data, cache_path)
    return data


class SequentialRecDataset(Dataset):
    """Creates training pairs (long_hist, recent_hist, pos_item) from chronological sequences."""

    def __init__(self, user_ids, train_seqs, num_items, max_long=50, max_recent=15, samples_per_user=3):
        self.samples = []
        self.num_items = num_items
        self.max_long = max_long
        self.max_recent = max_recent
        for u, seq in zip(user_ids, train_seqs):
            L = len(seq)
            if L < 2:
                continue
            # Take the last `samples_per_user` chronological steps per user for fast, rich training
            start = max(1, L - samples_per_user)
            for t in range(start, L):
                hist = seq[:t]
                self.samples.append((u, hist[-max_long:], hist[-max_recent:], seq[t]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        u, h_long, h_rec, pos = self.samples[idx]
        long_arr = np.zeros(self.max_long, dtype=np.int64)
        rec_arr = np.zeros(self.max_recent, dtype=np.int64)
        long_arr[-len(h_long):] = h_long
        rec_arr[-len(h_rec):] = h_rec
        return u, long_arr, rec_arr, pos


class EvalRecDataset(Dataset):
    def __init__(self, user_ids, seqs, targets, max_long=50, max_recent=15, include_val_in_hist=None):
        self.user_ids = user_ids
        self.seqs = seqs
        self.targets = targets
        self.max_long = max_long
        self.max_recent = max_recent
        self.include_val = include_val_in_hist

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, idx):
        u = self.user_ids[idx]
        hist = self.seqs[idx]
        if self.include_val is not None:
            hist = hist + [self.include_val[idx]]
        h_long = hist[-self.max_long:]
        h_rec = hist[-self.max_recent:]
        long_arr = np.zeros(self.max_long, dtype=np.int64)
        rec_arr = np.zeros(self.max_recent, dtype=np.int64)
        long_arr[-len(h_long):] = h_long
        rec_arr[-len(h_rec):] = h_rec
        return u, long_arr, rec_arr, self.targets[idx]
