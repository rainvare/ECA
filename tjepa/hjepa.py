"""H-JEPA de dos niveles para grafos de conceptos que evolucionan.

Nivel 1 (conceptos):  igual que TemporalGraphJEPA, pero el predictor de cada
                      concepto recibe además la predicción latente de su cluster.
Nivel 2 (clusters):   los conceptos se agrupan SIN etiquetas (clustering espectral
                      del grafo acumulado al cutoff, sin mirar el futuro). Cada
                      cluster se representa por su fila de conexiones con los demás
                      clusters + el pooling de los embeddings de sus conceptos.
                      Un JEPA propio, con historia más larga, predice el latente
                      futuro de cada cluster.

Así el modelo puede aprender "dos áreas se están acercando" (el fenómeno que
produce los saltos lejanos) sin que nadie le diga cuáles son las áreas.

Pérdida total = JEPA_nodo + λ · JEPA_cluster + VICReg en ambos niveles.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import SpectralClustering

from .model import GCNEncoder, vicreg_reg


# ------------------------------------------------------------------ clusters
def discover_clusters(E_cut: np.ndarray, W_cum_cut: np.ndarray, k: int, seed=0):
    """Clustering espectral sobre el grafo acumulado hasta el cutoff."""
    A = np.log1p(W_cum_cut.astype(np.float64))
    A = A + 1e-3  # conecta componentes aisladas con peso mínimo
    np.fill_diagonal(A, 0)
    sc = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=seed,
                            assign_labels="cluster_qr")
    return sc.fit_predict(A)


def cluster_graphs(S: torch.Tensor, labels: np.ndarray):
    """Grafo entre clusters por año: densidad de conexiones (T, K, K)."""
    K = int(labels.max()) + 1
    M = torch.tensor(np.eye(K)[labels], dtype=torch.float32)  # (N, K)
    B = M.T @ torch.log1p(S) @ M  # (T, K, K)
    size = M.sum(0)
    B = B / torch.outer(size, size)
    return B, M


# ------------------------------------------------------------------ módulos
class ClusterEncoder(nn.Module):
    def __init__(self, k, node_dim=64, hid=64, out=32):
        super().__init__()
        self.inp = nn.Linear(k + node_dim, hid)
        self.mix = nn.Linear(hid, hid)
        self.out = nn.Linear(hid, out)
        self.ln = nn.LayerNorm(hid)

    def forward(self, B, pooled):
        # B: (..., K, K) densidades; pooled: (..., K, node_dim)
        Bn = B / (B.amax(dim=(-1, -2), keepdim=True) + 1e-6)
        h = F.gelu(self.ln(self.inp(torch.cat([Bn * 10, pooled], -1))))
        P = torch.softmax(Bn * 20, -1)  # mensaje ponderado entre clusters
        h = F.gelu(self.mix(P @ h)) + h
        return self.out(h)


class SeqPredictor(nn.Module):
    """GRU sobre la historia + embedding de horizonte (+ contexto opcional)."""

    def __init__(self, dim, hid, n_h, ctx_dim=0):
        super().__init__()
        self.gru = nn.GRU(dim, hid, batch_first=True)
        self.h_emb = nn.Embedding(n_h, hid)
        self.mlp = nn.Sequential(nn.Linear(hid * 2 + dim + ctx_dim, hid), nn.GELU(),
                                 nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward(self, Zseq, h_idx, ctx=None):
        _, hT = self.gru(Zseq)
        hT = hT[-1]
        he = self.h_emb.weight[h_idx].expand(hT.shape[0], -1)
        last = Zseq[:, -1]
        parts = [hT, he, last] + ([ctx] if ctx is not None else [])
        return last + self.mlp(torch.cat(parts, -1))


class HierarchicalGraphJEPA(nn.Module):
    def __init__(self, n_nodes, n_in, labels, dim=64, cdim=32, window=5,
                 cwindow=8, horizons=(1, 3, 5), ema=0.99, lam=1.0, id_dim=0):
        super().__init__()
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.K = int(labels.max()) + 1
        self.window, self.cwindow = window, cwindow
        self.horizons = list(horizons)
        self.lam, self.ema = lam, ema
        self.ctx = GCNEncoder(n_nodes, n_in, id_dim=id_dim, out=dim)
        self.cctx = ClusterEncoder(self.K, dim, out=cdim)
        self.tgt, self.ctgt = copy.deepcopy(self.ctx), copy.deepcopy(self.cctx)
        for p in list(self.tgt.parameters()) + list(self.ctgt.parameters()):
            p.requires_grad_(False)
        self.cpred = SeqPredictor(cdim, 96, len(horizons))
        self.npred = SeqPredictor(dim, 128, len(horizons), ctx_dim=2 * cdim)

    @torch.no_grad()
    def update_target(self):
        for src, dst in [(self.ctx, self.tgt), (self.cctx, self.ctgt)]:
            for pc, pt in zip(src.parameters(), dst.parameters()):
                pt.mul_(self.ema).add_(pc.detach(), alpha=1 - self.ema)

    def pool(self, Z, M):
        # Z: (T, N, D), M: (N, K) -> (T, K, D)
        return (M.T @ Z) / M.sum(0)[:, None]

    def forward_ctx(self, Ahat, X, B, M, t, h_idx):
        """Devuelve predicciones de nivel nodo y cluster + historias."""
        L = max(self.window, self.cwindow)
        sl = slice(t - L + 1, t + 1)
        Z = self.ctx(Ahat[sl], X[sl])                       # (L, N, D)
        C = self.cctx(B[sl], self.pool(Z, M))               # (L, K, cdim)
        cseq = C.transpose(0, 1)                            # (K, L, cdim)
        chat = self.cpred(cseq, h_idx)                      # (K, cdim)
        ccur = cseq[:, -1]
        lab = self.labels
        nctx = torch.cat([chat[lab], chat[lab] - ccur[lab]], -1)  # destino y desplazamiento del cluster
        zseq = Z[-self.window:].transpose(0, 1)             # (N, W, D)
        zhat = self.npred(zseq, h_idx, nctx)
        return zhat, zseq[:, -1], chat, ccur

    @torch.no_grad()
    def targets(self, Ahat, X, B, M, t):
        Zt = self.tgt(Ahat[t:t + 1], X[t:t + 1])
        Ct = self.ctgt(B[t:t + 1], self.pool(Zt, M))
        return Zt[0], Ct[0]

    def loss(self, Ahat, X, B, M, t, h_idx, mask_rate=0.2, w_var=1.0, w_cov=0.5):
        delta = self.horizons[h_idx]
        L = max(self.window, self.cwindow)
        Actx = Ahat
        if mask_rate > 0:
            sl = slice(t - L + 1, t + 1)
            n = Ahat.shape[-1]
            keep = torch.triu((torch.rand_like(Ahat[sl]) > mask_rate).float(), 1)
            keep = keep + keep.transpose(-1, -2) + torch.eye(n)
            Actx = Ahat.clone()
            Actx[sl] = Ahat[sl] * keep / (1 - mask_rate * (1 - torch.eye(n)))
        zhat, zcur, chat, ccur = self.forward_ctx(Actx, X, B, M, t, h_idx)
        ztgt, ctgt = self.targets(Ahat, X, B, M, t + delta)
        ln = (F.normalize(zhat, dim=-1) - F.normalize(ztgt, dim=-1)).pow(2).sum(-1).mean()
        lc = (F.normalize(chat, dim=-1) - F.normalize(ctgt, dim=-1)).pow(2).sum(-1).mean()
        v1, c1 = vicreg_reg(zcur)
        v2, c2 = vicreg_reg(ccur)
        total = ln + self.lam * lc + w_var * (v1 + v2) + w_cov * (c1 + c2)
        return total, dict(node=ln.item(), cluster=lc.item(), var=(v1 + v2).item(), cov=(c1 + c2).item())

    @torch.no_grad()
    def embed(self, Ahat, X, B, M, t, h_idx):
        self.eval()
        zhat, zcur, chat, ccur = self.forward_ctx(Ahat, X, B, M, t, h_idx)
        self.train()
        return zhat.numpy(), zcur.numpy(), chat.numpy(), ccur.numpy()
