import os
import sys
import json
import time
import math
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import load_microlens, load_kuairec, SequentialRecDataset, EvalRecDataset
from model import VideoManifoldEncoder, PPLA


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pretrain_manifold(data, d_model=64, epochs=15, batch_size=1024, lr=1e-3, tau_v=0.1, device="cuda"):
    """Stage I: Viewer-independent multimodal contrastive manifold pretraining."""
    modalities = {m: t.to(device) for m, t in data["modalities"].items()}
    mod_dims = {m: t.size(1) for m, t in modalities.items()}
    num_items = data["num_items"]

    encoder = VideoManifoldEncoder(mod_dims, d_model=d_model, dropout=0.15).to(device)
    opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-5)

    item_indices = torch.arange(1, num_items + 1, device=device)
    encoder.train()
    for ep in range(epochs):
        perm = item_indices[torch.randperm(num_items, device=device)]
        total_loss = 0.0
        steps = 0
        for s in range(0, num_items, batch_size):
            idx = perm[s:s + batch_size]
            if idx.size(0) < 16:
                continue
            batch_mods = {m: t[idx] for m, t in modalities.items()}
            z1 = encoder(batch_mods, drop_prob=0.25)
            z2 = encoder(batch_mods, drop_prob=0.25)
            logits = torch.matmul(z1, z2.t()) / tau_v
            labels = torch.arange(idx.size(0), device=device)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            steps += 1

    encoder.eval()
    z0 = torch.zeros(num_items + 1, d_model, device=device)
    with torch.no_grad():
        for s in range(1, num_items + 1, batch_size):
            e = min(s + batch_size, num_items + 1)
            idx = torch.arange(s, e, device=device)
            batch_mods = {m: t[idx] for m, t in modalities.items()}
            z0[idx] = encoder(batch_mods, drop_prob=0.0)
    return z0.cpu()


@torch.no_grad()
def evaluate_sampled(model, eval_loader, num_items, num_neg=100, device="cuda", eval_seed=2026):
    """Consistent 1-pos + 100-neg sampled ranking evaluation (fast & low variance)."""
    model.eval()
    U = model.get_orthogonal_bases()
    rng = np.random.default_rng(eval_seed)

    hr10, ndcg10, mrr10, hr20, ndcg20 = 0.0, 0.0, 0.0, 0.0, 0.0
    total = 0

    for u_ids, long_ids, rec_ids, pos_ids in eval_loader:
        B = u_ids.size(0)
        u_ids = u_ids.to(device)
        long_ids = long_ids.to(device)
        rec_ids = rec_ids.to(device)
        pos_np = pos_ids.numpy()

        negs = rng.integers(1, num_items + 1, size=(B, num_neg))
        # Ensure negatives != pos
        clash = (negs == pos_np[:, None])
        if clash.any():
            negs[clash] = (negs[clash] % num_items) + 1
        cands = np.concatenate([pos_np[:, None], negs], axis=1)  # col 0 is positive
        cand_ids = torch.from_numpy(cands).long().to(device)

        r_u, d_ut, pi_u, anchors = model.encode_user_state(long_ids, rec_ids)
        scores = model.score_candidates(u_ids, r_u, d_ut, pi_u, anchors, cand_ids, U=U)
        # Rank of col 0 (1-indexed)
        pos_score = scores[:, 0:1]
        ranks = (scores[:, 1:] >= pos_score).sum(dim=1).cpu().numpy() + 1

        for rk in ranks:
            if rk <= 10:
                hr10 += 1.0
                ndcg10 += 1.0 / math.log2(rk + 1)
                mrr10 += 1.0 / rk
            if rk <= 20:
                hr20 += 1.0
                ndcg20 += 1.0 / math.log2(rk + 1)
        total += B

    return {
        "HR@10": hr10 / total,
        "NDCG@10": ndcg10 / total,
        "MRR@10": mrr10 / total,
        "HR@20": hr20 / total,
        "NDCG@20": ndcg20 / total,
    }


def train_one_model(
    data,
    z0,
    mode="ppla",
    K=8,
    rank=12,
    epsilon=0.35,
    d_model=64,
    epochs=12,
    batch_size=1024,
    lr=1e-3,
    seed=42,
    max_eval_users=3000,
    max_long=40,
    max_recent=15,
    num_neg_train=16,
    device="cuda",
):
    set_seed(seed)
    num_items = data["num_items"]
    num_users = data["num_users"]

    # Subsample eval users deterministically if > max_eval_users
    n_all = len(data["user_ids"])
    rng = np.random.default_rng(12345)
    if n_all > max_eval_users:
        eval_idx = np.sort(rng.choice(n_all, size=max_eval_users, replace=False))
    else:
        eval_idx = np.arange(n_all)

    eval_u = [data["user_ids"][i] for i in eval_idx]
    eval_seq = [data["train_seqs"][i] for i in eval_idx]
    eval_val = [data["val_targets"][i] for i in eval_idx]
    eval_test = [data["test_targets"][i] for i in eval_idx]

    # For fast, clean training on 100K users, use up to 25K training users if dataset is huge
    max_train_users = 25000
    if n_all > max_train_users:
        train_idx = np.unique(np.concatenate([eval_idx, rng.choice(n_all, size=max_train_users, replace=False)]))
    else:
        train_idx = np.arange(n_all)

    tr_u = [data["user_ids"][i] for i in train_idx]
    tr_seq = [data["train_seqs"][i] for i in train_idx]

    train_ds = SequentialRecDataset(tr_u, tr_seq, num_items, max_long=max_long, max_recent=max_recent, samples_per_user=4)
    val_ds = EvalRecDataset(eval_u, eval_seq, eval_val, max_long=max_long, max_recent=max_recent)
    test_ds = EvalRecDataset(eval_u, eval_seq, eval_test, max_long=max_long, max_recent=max_recent, include_val_in_hist=eval_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

    model = PPLA(
        z0=z0.to(device),
        num_users=num_users,
        d_model=d_model,
        K=K,
        rank=rank,
        epsilon=epsilon,
        max_recent=max_recent,
        mode=mode,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    best_val = -1.0
    best_state = None
    patience = 3
    bad_epochs = 0
    epoch_times = []

    torch.cuda.reset_peak_memory_stats(device)
    for ep in range(epochs):
        t0 = time.perf_counter()
        model.train()
        for u_ids, long_ids, rec_ids, pos_ids in train_loader:
            B = u_ids.size(0)
            u_ids = u_ids.to(device, non_blocking=True)
            long_ids = long_ids.to(device, non_blocking=True)
            rec_ids = rec_ids.to(device, non_blocking=True)
            pos_ids = pos_ids.to(device, non_blocking=True)

            neg_ids = torch.randint(1, num_items + 1, (B, num_neg_train), device=device)
            cand_ids = torch.cat([pos_ids.unsqueeze(1), neg_ids], dim=1)  # [B, 1 + num_neg_train]

            U = model.get_orthogonal_bases()
            r_u, d_ut, pi_u, anchors = model.encode_user_state(long_ids, rec_ids)
            scores = model.score_candidates(u_ids, r_u, d_ut, pi_u, anchors, cand_ids, U=U)

            # L_rank (BPR on pos vs first neg) + L_seq (CE over 1+num_neg_train candidates)
            l_rank = -F.logsigmoid(scores[:, 0] - scores[:, 1]).mean()
            labels = torch.zeros(B, dtype=torch.long, device=device)
            l_seq = F.cross_entropy(scores, labels)

            r_bal, r_div, r_drift = model.regularizers(pi_u, U, pos_ids)
            loss = l_rank + 0.5 * l_seq + 0.02 * r_bal + 0.02 * r_div + 0.05 * r_drift

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        torch.cuda.synchronize(device)
        epoch_times.append(time.perf_counter() - t0)

        val_m = evaluate_sampled(model, val_loader, num_items, num_neg=100, device=device, eval_seed=1000)
        if val_m["NDCG@10"] > best_val:
            best_val = val_m["NDCG@10"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_m = evaluate_sampled(model, test_loader, num_items, num_neg=100, device=device, eval_seed=2026)

    return {
        "metrics": test_m,
        "val_ndcg10": best_val,
        "params": n_params,
        "sec_per_epoch": float(np.mean(epoch_times)),
        "peak_mem_mb": float(peak_mem_mb),
    }, model, test_loader


@torch.no_grad()
def benchmark_inference_latency(model, num_items, batch_size=256, num_cands=1000, n_runs=50, device="cuda"):
    """Measures true GPU wall-clock online latency (ms per batch & ms per 1,000 candidates per user)."""
    model.eval()
    u_ids = torch.randint(1, 1000, (batch_size,), device=device)
    long_ids = torch.randint(1, num_items + 1, (batch_size, 40), device=device)
    rec_ids = torch.randint(1, num_items + 1, (batch_size, 15), device=device)
    cand_ids = torch.randint(1, num_items + 1, (batch_size, num_cands), device=device)

    U = model.get_orthogonal_bases()
    r_u, d_ut, pi_u, anchors = model.encode_user_state(long_ids, rec_ids)

    # Warmup uncached
    for _ in range(5):
        _ = model.score_candidates(u_ids, r_u, d_ut, pi_u, anchors, cand_ids, U=U)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = model.score_candidates(u_ids, r_u, d_ut, pi_u, anchors, cand_ids, U=U)
    torch.cuda.synchronize(device)
    uncached_ms_per_user = (time.perf_counter() - t0) * 1000.0 / (n_runs * batch_size)

    cached_ms_per_user = None
    if model.mode in ("ppla", "shared_projector"):
        model.precompute_offline_cache()
        for _ in range(5):
            _ = model.score_cached(u_ids, pi_u, anchors, cand_ids)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = model.score_cached(u_ids, pi_u, anchors, cand_ids)
        torch.cuda.synchronize(device)
        cached_ms_per_user = (time.perf_counter() - t0) * 1000.0 / (n_runs * batch_size)

    return {
        "uncached_ms_per_1k_cands": uncached_ms_per_user,
        "cached_ms_per_1k_cands": cached_ms_per_user,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["microlens", "kuairec"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = f"cuda:{args.gpu}"
    print(f"[{args.dataset}] Loading dataset on {device}...", flush=True)
    data = load_microlens() if args.dataset == "microlens" else load_kuairec()
    print(f"[{args.dataset}] Loaded: users={len(data['user_ids'])}, items={data['num_items']}", flush=True)

    print(f"[{args.dataset}] Stage I: Pretraining shared video manifold...", flush=True)
    z0 = pretrain_manifold(data, d_model=64, epochs=15, device=device)

    results = {"dataset": data["name"], "sensitivity": {}, "score_family": {}, "efficiency": {}}

    # 1. Hyperparameter sensitivity sweeps: K, r, epsilon
    print(f"[{args.dataset}] Running K sweep...", flush=True)
    results["sensitivity"]["K"] = {}
    for K in [2, 4, 8, 12, 16]:
        res, _, _ = train_one_model(data, z0, mode="ppla", K=K, rank=12, epsilon=0.35, seed=42, device=device)
        results["sensitivity"]["K"][str(K)] = res["metrics"]
        print(f"  K={K:2d} -> HR@10={res['metrics']['HR@10']:.4f}, NDCG@10={res['metrics']['NDCG@10']:.4f}", flush=True)

    print(f"[{args.dataset}] Running rank r sweep...", flush=True)
    results["sensitivity"]["r"] = {}
    for r in [4, 8, 12, 16, 24]:
        res, _, _ = train_one_model(data, z0, mode="ppla", K=8, rank=r, epsilon=0.35, seed=42, device=device)
        results["sensitivity"]["r"][str(r)] = res["metrics"]
        print(f"  r={r:2d} -> HR@10={res['metrics']['HR@10']:.4f}, NDCG@10={res['metrics']['NDCG@10']:.4f}", flush=True)

    print(f"[{args.dataset}] Running epsilon sweep...", flush=True)
    results["sensitivity"]["epsilon"] = {}
    for eps in [0.0, 0.15, 0.35, 0.55, 1.0]:
        res, _, _ = train_one_model(data, z0, mode="ppla", K=8, rank=12, epsilon=eps, seed=42, device=device)
        results["sensitivity"]["epsilon"][str(eps)] = res["metrics"]
        print(f"  eps={eps:.2f} -> HR@10={res['metrics']['HR@10']:.4f}, NDCG@10={res['metrics']['NDCG@10']:.4f}", flush=True)

    # 2. Controlled 5-way score-family comparison (3 seeds) + Efficiency & Serving Latency
    print(f"[{args.dataset}] Running 3-seed score-family & efficiency benchmarks...", flush=True)
    for mode in ["dynamic_dot", "generic_moe", "linear_projection", "shared_projector", "ppla"]:
        seed_metrics = []
        last_model = None
        last_res = None
        for seed in [42, 43, 44]:
            res, mdl, _ = train_one_model(data, z0, mode=mode, K=8, rank=12, epsilon=0.35, seed=seed, device=device)
            seed_metrics.append(res["metrics"])
            last_model = mdl
            last_res = res

        hr_vals = [m["HR@10"] for m in seed_metrics]
        ndcg_vals = [m["NDCG@10"] for m in seed_metrics]
        mrr_vals = [m["MRR@10"] for m in seed_metrics]
        lat = benchmark_inference_latency(last_model, data["num_items"], device=device)

        results["score_family"][mode] = {
            "params": last_res["params"],
            "HR@10_mean": float(np.mean(hr_vals)),
            "HR@10_std": float(np.std(hr_vals)),
            "NDCG@10_mean": float(np.mean(ndcg_vals)),
            "NDCG@10_std": float(np.std(ndcg_vals)),
            "MRR@10_mean": float(np.mean(mrr_vals)),
            "MRR@10_std": float(np.std(mrr_vals)),
        }
        results["efficiency"][mode] = {
            "params": last_res["params"],
            "sec_per_epoch": last_res["sec_per_epoch"],
            "peak_mem_mb": last_res["peak_mem_mb"],
            "uncached_ms_per_1k_cands": lat["uncached_ms_per_1k_cands"],
            "cached_ms_per_1k_cands": lat["cached_ms_per_1k_cands"],
        }
        print(
            f"  [{mode:17s}] HR@10={np.mean(hr_vals):.4f}±{np.std(hr_vals):.4f} | "
            f"NDCG@10={np.mean(ndcg_vals):.4f}±{np.std(ndcg_vals):.4f} | "
            f"ep={last_res['sec_per_epoch']:.2f}s | uncached={lat['uncached_ms_per_1k_cands']:.4f}ms | cached={lat['cached_ms_per_1k_cands']}",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[{args.dataset}] Saved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
