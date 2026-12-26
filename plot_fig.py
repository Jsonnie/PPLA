import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), dpi=300)

K_vals = [2, 4, 8, 12, 16]
ml_K = [0.2074, 0.2379, 0.2515, 0.2511, 0.2505]
kr_K = [0.5992, 0.6007, 0.6123, 0.6034, 0.6083]

r_vals = [4, 8, 12, 16, 24]
ml_r = [0.2260, 0.2334, 0.2515, 0.2504, 0.2600]
kr_r = [0.5974, 0.5997, 0.6123, 0.6136, 0.6130]

eps_vals = [0.00, 0.15, 0.35, 0.55, 1.00]
ml_eps = [0.2247, 0.2324, 0.2515, 0.2523, 0.2583]
kr_eps = [0.6000, 0.5951, 0.6123, 0.6129, 0.6064]

panels = [
    (axes[0], K_vals, ml_K, kr_K, r"Number of Groups $K$", r"(a) Group Count $K$", 8),
    (axes[1], r_vals, ml_r, kr_r, r"Subspace Rank $r$", r"(b) Subspace Rank $r$", 12),
    (axes[2], eps_vals, ml_eps, kr_eps, r"Anchor Bound $\epsilon$", r"(c) Anchor Radius $\epsilon$", 0.35),
]

c_ml = "#1f6f8b"
c_kr = "#d96b27"

for ax, xs, y_ml, y_kr, xlabel, title, default_x in panels:
    x_pos = np.arange(len(xs))
    l1 = ax.plot(x_pos, y_ml, marker="o", linewidth=2.0, markersize=6, color=c_ml, label="MicroLens-100K")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(v) for v in xs])
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontweight="bold", pad=8)
    ax.set_ylabel("NDCG@10 (MicroLens)", color=c_ml)
    ax.tick_params(axis="y", labelcolor=c_ml)
    ax.set_ylim(min(y_ml) - 0.015, max(y_ml) + 0.015)

    d_idx = xs.index(default_x)
    ax.axvline(d_idx, color="#888888", linestyle=":", linewidth=1.3, alpha=0.85)

    ax2 = ax.twinx()
    l2 = ax2.plot(x_pos, y_kr, marker="s", linewidth=2.0, markersize=5.5, linestyle="--", color=c_kr, label="KuaiRec")
    ax2.set_ylabel("NDCG@10 (KuaiRec)", color=c_kr)
    ax2.tick_params(axis="y", labelcolor=c_kr)
    ax2.set_ylim(min(y_kr) - 0.008, max(y_kr) + 0.008)
    ax2.grid(False)

    if ax is axes[0]:
        lines = l1 + l2
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc="lower right", frameon=True, framealpha=0.92, edgecolor="#cccccc")

plt.tight_layout(w_pad=2.2)
plt.savefig("/root/autodl-tmp/PPLA_code/results/hyperparam_sensitivity.png", dpi=300, bbox_inches="tight")
print("FIGURE_SAVED_OK")
