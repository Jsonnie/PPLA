import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class VideoManifoldEncoder(nn.Module):
    """Stage I: Viewer-independent multimodal fusion encoder with InfoNCE anchoring."""

    def __init__(self, modality_dims: dict, d_model: int = 64, dropout: float = 0.15):
        super().__init__()
        self.modality_names = list(modality_dims.keys())
        self.encoders = nn.ModuleDict({
            m: nn.Sequential(
                nn.Linear(dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            for m, dim in modality_dims.items()
        })
        self.fusion = nn.Sequential(
            nn.Linear(d_model * len(self.modality_names), d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, mod_feats: dict, drop_prob: float = 0.0) -> torch.Tensor:
        zs = []
        B = next(iter(mod_feats.values())).size(0)
        device = next(iter(mod_feats.values())).device
        keep_masks = []
        if drop_prob > 0.0 and self.training and len(self.modality_names) > 1:
            for _ in self.modality_names:
                keep_masks.append((torch.rand(B, 1, device=device) > drop_prob).float())
            # Guarantee at least one modality is kept per sample
            stacked = torch.stack(keep_masks, dim=0)  # [M, B, 1]
            all_zero = (stacked.sum(dim=0) == 0).squeeze(-1)
            if all_zero.any():
                rand_m = torch.randint(0, len(self.modality_names), (int(all_zero.sum()),), device=device)
                idx = torch.where(all_zero)[0]
                stacked[rand_m, idx, 0] = 1.0
            keep_masks = [stacked[i] for i in range(len(self.modality_names))]
        else:
            keep_masks = [None] * len(self.modality_names)

        for i, m in enumerate(self.modality_names):
            h = self.encoders[m](mod_feats[m])
            if keep_masks[i] is not None:
                h = h * keep_masks[i]
            zs.append(h)
        fused = self.fusion(torch.cat(zs, dim=-1))
        return F.normalize(fused, p=2, dim=-1)


class HistoryBackbone(nn.Module):
    """Shared long-term and recent-history encoders used across PPLA and all scoring controls."""

    def __init__(self, d_model: int = 64, max_recent: int = 15, nhead: int = 4, dropout: float = 0.15):
        super().__init__()
        self.d_model = d_model
        # Long-term attention pooling encoder E_long
        self.long_proj = nn.Linear(d_model, d_model)
        self.long_attn = nn.Linear(d_model, 1)
        self.long_norm = nn.LayerNorm(d_model)

        # Recent-history 1-layer 4-head Transformer encoder E_short
        self.pos_emb = nn.Embedding(max_recent + 1, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.short_transformer = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.short_norm = nn.LayerNorm(d_model)

    def encode_long(self, long_embs: torch.Tensor, long_mask: torch.Tensor) -> torch.Tensor:
        # long_embs: [B, L, d], long_mask: [B, L] (True = valid)
        h = torch.tanh(self.long_proj(long_embs))
        scores = self.long_attn(h).squeeze(-1)  # [B, L]
        scores = scores.masked_fill(~long_mask, -1e9)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        r_u = (long_embs * w).sum(dim=1)
        return self.long_norm(r_u)

    def encode_short(self, rec_embs: torch.Tensor, rec_mask: torch.Tensor) -> torch.Tensor:
        # rec_embs: [B, S, d], rec_mask: [B, S] (True = valid)
        B, S, _ = rec_embs.shape
        pos = torch.arange(S, device=rec_embs.device).unsqueeze(0).expand(B, S)
        x = rec_embs + self.pos_emb(pos)
        key_padding_mask = ~rec_mask
        # Avoid all-masked rows
        all_pad = key_padding_mask.all(dim=-1)
        if all_pad.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_pad, -1] = False
        out = self.short_transformer(x, src_key_padding_mask=key_padding_mask)
        # Take the last valid token (right-aligned padding -> index -1)
        return self.short_norm(out[:, -1, :])


class PPLA(nn.Module):
    """
    PPLA: Dual-Timescale Personalized Projection on a Shared Video Manifold.
    Supports exact PPLA plus controlled score-family variants:
      mode in {'ppla', 'linear_projection', 'shared_projector', 'generic_moe', 'dynamic_dot'}
    """

    def __init__(
        self,
        z0: torch.Tensor,
        num_users: int,
        d_model: int = 64,
        K: int = 8,
        rank: int = 12,
        epsilon: float = 0.35,
        tau_g: float = 0.8,
        tau_s: float = 1.0,
        max_recent: int = 15,
        dropout: float = 0.15,
        alpha_adapter: float = 0.25,
        delta_div: float = 1.5,
        mode: str = "ppla",
        use_adapter: bool = True,
        hard_routing: bool = False,
        unconstrained_bases: bool = False,
        unbounded_anchor: bool = False,
        use_long_encoder: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.K = K
        self.rank = rank
        self.epsilon = epsilon
        self.tau_g = tau_g
        self.tau_s = tau_s
        self.alpha_adapter = alpha_adapter
        self.delta_div = delta_div
        self.mode = mode
        self.use_adapter = use_adapter
        self.hard_routing = hard_routing
        self.unconstrained_bases = unconstrained_bases
        self.unbounded_anchor = unbounded_anchor
        self.use_long_encoder = use_long_encoder

        num_items_plus_pad = z0.size(0)
        self.register_buffer("z0", z0.clone())

        # Lightweight residual adapter Delta_v + small item residual for collaborative alignment
        self.adapter = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.item_id_res = nn.Embedding(num_items_plus_pad, d_model, padding_idx=0)
        nn.init.normal_(self.item_id_res.weight, std=0.02)
        with torch.no_grad():
            self.item_id_res.weight[0].zero_()

        self.item_bias = nn.Embedding(num_items_plus_pad, 1, padding_idx=0)
        nn.init.zeros_(self.item_bias.weight)
        self.user_bias = nn.Embedding(num_users + 1, 1, padding_idx=0)
        nn.init.zeros_(self.user_bias.weight)

        self.history_backbone = HistoryBackbone(d_model=d_model, max_recent=max_recent, nhead=4, dropout=dropout)

        # Slow timescale: soft group router G(r_u)
        self.router = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, K),
        )

        # Subspace parameters W_k -> QR -> U_k in R^{d x r}, centers c_k in R^d
        num_planes = 1 if mode == "shared_projector" else K
        self.W_bases = nn.Parameter(torch.randn(num_planes, d_model, rank) * (1.0 / math.sqrt(d_model)))
        self.centers = nn.Parameter(torch.zeros(num_planes, d_model))

        # Group prototypes mu_k in R^r, anchor displacement maps B_k, C_k, diagonal precision lambda_k
        self.mu = nn.Parameter(torch.randn(K, rank) * 0.1)
        self.B_short = nn.Parameter(torch.randn(K, rank, d_model) * (1.0 / math.sqrt(d_model)))
        self.C_long = nn.Parameter(torch.randn(K, rank, d_model) * (1.0 / math.sqrt(d_model)))
        self.log_prec = nn.Parameter(torch.zeros(K, rank))

        # Generic MoE & Dynamic Dot Product heads
        if mode == "generic_moe":
            self.moe_experts = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(d_model * 2, d_model),
                    nn.GELU(),
                    nn.Linear(d_model, d_model),
                )
                for _ in range(K)
            ])
        elif mode == "dynamic_dot":
            self.dot_fuse = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )

        # Inference cache
        self._cached_zv = None
        self._cached_qkv = None
        self._cached_prec = None

    def get_video_embeddings(self, item_ids: torch.Tensor = None) -> torch.Tensor:
        if item_ids is None:
            z0 = self.z0
            id_res = self.item_id_res.weight
        else:
            z0 = self.z0[item_ids]
            id_res = self.item_id_res(item_ids)
        if not self.use_adapter:
            return z0
        delta = self.adapter(z0) + id_res
        zv = F.normalize(z0 + self.alpha_adapter * delta, p=2, dim=-1)
        if item_ids is None:
            zv = zv.clone()
            zv[0] = 0.0
        else:
            zv = zv * (item_ids != 0).unsqueeze(-1).float()
        return zv

    def get_orthogonal_bases(self) -> torch.Tensor:
        # Returns U: [num_planes, d, r]
        if self.unconstrained_bases:
            return F.normalize(self.W_bases, p=2, dim=1)
        # Differentiable reduced QR factorization
        U_list = []
        for k in range(self.W_bases.size(0)):
            q, _ = torch.linalg.qr(self.W_bases[k], mode="reduced")
            U_list.append(q)
        return torch.stack(U_list, dim=0)

    def encode_user_state(self, long_ids: torch.Tensor, rec_ids: torch.Tensor):
        long_mask = long_ids != 0
        rec_mask = rec_ids != 0
        long_embs = self.get_video_embeddings(long_ids)
        rec_embs = self.get_video_embeddings(rec_ids)

        d_ut = self.history_backbone.encode_short(rec_embs, rec_mask)
        if self.use_long_encoder:
            r_u = self.history_backbone.encode_long(long_embs, long_mask)
        else:
            r_u = d_ut

        logits = self.router(r_u) / self.tau_g
        if self.hard_routing:
            pi_u = F.gumbel_softmax(logits, tau=0.5, hard=True, dim=-1)
        else:
            pi_u = torch.softmax(logits, dim=-1)  # [B, K]

        # Dynamic anchors a_{u,t}^{(k)}: [B, K, r]
        disp = torch.einsum("krd,bd->bkr", self.B_short, d_ut) + torch.einsum("krd,bd->bkr", self.C_long, r_u)
        if self.unbounded_anchor:
            anchors = self.mu.unsqueeze(0) + disp
        else:
            anchors = self.mu.unsqueeze(0) + self.epsilon * torch.tanh(disp)

        return r_u, d_ut, pi_u, anchors

    def score_candidates(self, u_ids, r_u, d_ut, pi_u, anchors, cand_ids, U=None, all_zv=None):
        """
        cand_ids: [B, C] or None (if None, score all items 1..N using all_zv)
        Returns scores: [B, C] (or [B, N])
        """
        B = r_u.size(0)
        b_u = self.user_bias(u_ids)  # [B, 1]

        if cand_ids is None:
            zv = all_zv[1:]  # [N, d]
            b_v = self.item_bias.weight[1:].squeeze(-1).unsqueeze(0)  # [1, N]
            full_catalog = True
        else:
            zv = self.get_video_embeddings(cand_ids)  # [B, C, d]
            b_v = self.item_bias(cand_ids).squeeze(-1)  # [B, C]
            full_catalog = False

        if self.mode == "dynamic_dot":
            u_vec = F.normalize(self.dot_fuse(torch.cat([r_u, d_ut], dim=-1)), p=2, dim=-1)
            if full_catalog:
                raw = torch.matmul(u_vec, zv.t()) * 10.0
            else:
                raw = torch.einsum("bd,bcd->bc", u_vec, zv) * 10.0
            return raw + b_v + b_u

        if self.mode == "generic_moe":
            h_in = torch.cat([r_u, d_ut], dim=-1)
            experts = torch.stack([F.normalize(exp(h_in), p=2, dim=-1) for exp in self.moe_experts], dim=1)  # [B, K, d]
            if full_catalog:
                # [B, K, N]
                sim = torch.einsum("bkd,nd->bkn", experts, zv) * 10.0
            else:
                sim = torch.einsum("bkd,bcd->bkc", experts, zv) * 10.0
            scores = torch.logsumexp(torch.log(pi_u.clamp_min(1e-8)).unsqueeze(-1) + sim / self.tau_s, dim=1)
            return scores + b_v + b_u

        if U is None:
            U = self.get_orthogonal_bases()  # [P, d, r]
        prec = F.softplus(self.log_prec)  # [K, r]

        if self.mode == "shared_projector":
            U_use = U.expand(self.K, -1, -1)
            c_use = self.centers.expand(self.K, -1)
        else:
            U_use = U
            c_use = self.centers

        if full_catalog:
            # q_{k,v}: [K, N, r]
            diff = zv.unsqueeze(0) - c_use.unsqueeze(1)  # [K, N, d]
            q_kv = torch.einsum("knd,kdr->knr", diff, U_use)  # [K, N, r]
            if self.mode == "linear_projection":
                # Collapsible linear projected score: (a^{(k)})^T q_{k,v}
                lin = torch.einsum("bkr,knr->bkn", anchors, q_kv) * 5.0
                scores = torch.logsumexp(torch.log(pi_u.clamp_min(1e-8)).unsqueeze(-1) + lin / self.tau_s, dim=1)
                return scores + b_v + b_u
            # Quadratic projection energy e_k = ||Lambda_k^{1/2}(q_{k,v} - a^{(k)})||^2
            # Expand ||p*(q - a)||^2 = sum(p*q^2) - 2*sum(p*a*q) + sum(p*a^2) for memory efficiency!
            p = prec  # [K, r]
            q_sq = (p.unsqueeze(1) * (q_kv ** 2)).sum(dim=-1)  # [K, N]
            a_sq = (p.unsqueeze(0) * (anchors ** 2)).sum(dim=-1)  # [B, K]
            cross = torch.einsum("bkr,knr->bkn", anchors * p.unsqueeze(0), q_kv)  # [B, K, N]
            energy = q_sq.unsqueeze(0) - 2.0 * cross + a_sq.unsqueeze(-1)  # [B, K, N]
            scores = torch.logsumexp(torch.log(pi_u.clamp_min(1e-8)).unsqueeze(-1) - energy / self.tau_s, dim=1)
            return scores + b_v + b_u
        else:
            # zv: [B, C, d] -> q_{k,v}: [B, K, C, r]
            diff = zv.unsqueeze(1) - c_use.unsqueeze(0).unsqueeze(2)  # [B, K, C, d]
            q_kv = torch.einsum("bkcd,kdr->bkcr", diff, U_use)
            if self.mode == "linear_projection":
                lin = torch.einsum("bkr,bkcr->bkc", anchors, q_kv) * 5.0
                scores = torch.logsumexp(torch.log(pi_u.clamp_min(1e-8)).unsqueeze(-1) + lin / self.tau_s, dim=1)
                return scores + b_v + b_u
            delta = q_kv - anchors.unsqueeze(2)  # [B, K, C, r]
            energy = (prec.unsqueeze(0).unsqueeze(2) * (delta ** 2)).sum(dim=-1)  # [B, K, C]
            scores = torch.logsumexp(torch.log(pi_u.clamp_min(1e-8)).unsqueeze(-1) - energy / self.tau_s, dim=1)
            return scores + b_v + b_u

    def regularizers(self, pi_u: torch.Tensor, U: torch.Tensor, item_ids_sample: torch.Tensor):
        # 1. Balance loss R_bal
        mean_pi = pi_u.mean(dim=0)
        r_bal = ((mean_pi - 1.0 / self.K) ** 2).sum()

        # 2. Subspace diversity R_div
        if U.size(0) > 1:
            P = torch.einsum("kdr,kfr->kdf", U, U)  # [K, d, d]
            diff = P.unsqueeze(1) - P.unsqueeze(0)  # [K, K, d, d]
            sq_dist = (diff ** 2).sum(dim=(-1, -2))  # [K, K]
            triu = torch.triu_indices(U.size(0), U.size(0), offset=1, device=U.device)
            r_div = F.relu(self.delta_div - sq_dist[triu[0], triu[1]]).mean()
        else:
            r_div = torch.tensor(0.0, device=pi_u.device)

        # 3. Manifold drift R_drift
        if self.use_adapter:
            zv = self.get_video_embeddings(item_ids_sample)
            z0 = self.z0[item_ids_sample]
            r_drift = ((zv - z0) ** 2).sum(dim=-1).mean()
        else:
            r_drift = torch.tensor(0.0, device=pi_u.device)

        return r_bal, r_div, r_drift

    @torch.no_grad()
    def precompute_offline_cache(self):
        """Stage III: Cache z_v and all K projected video coordinates q_{k,v} offline for O(Kr) online serving."""
        all_zv = self.get_video_embeddings(None)  # [N+1, d]
        U = self.get_orthogonal_bases()
        if self.mode == "shared_projector":
            U = U.expand(self.K, -1, -1)
            c = self.centers.expand(self.K, -1)
        else:
            c = self.centers
        diff = all_zv.unsqueeze(0) - c.unsqueeze(1)  # [K, N+1, d]
        q_kv = torch.einsum("knd,kdr->knr", diff, U)  # [K, N+1, r]
        self._cached_zv = all_zv
        self._cached_qkv = q_kv
        self._cached_prec = F.softplus(self.log_prec)

    @torch.no_grad()
    def score_cached(self, u_ids, pi_u, anchors, cand_ids):
        """O(Kr) online scoring using offline cached q_{k,v}."""
        # cand_ids: [B, C]
        q_kv = self._cached_qkv[:, cand_ids, :].permute(1, 0, 2, 3)  # [B, K, C, r]
        delta = q_kv - anchors.unsqueeze(2)
        energy = (self._cached_prec.unsqueeze(0).unsqueeze(2) * (delta ** 2)).sum(dim=-1)
        scores = torch.logsumexp(torch.log(pi_u.clamp_min(1e-8)).unsqueeze(-1) - energy / self.tau_s, dim=1)
        return scores + self.item_bias(cand_ids).squeeze(-1) + self.user_bias(u_ids)
