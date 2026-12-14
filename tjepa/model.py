"""Temporal Graph JEPA (no generativo).

Idea: no reconstruimos el grafo futuro (eso sería generativo). Predecimos la
*representación* que el encoder-objetivo le daría a cada concepto en el año
t+Δ, a partir de la historia de representaciones hasta t.

  contexto:  A_{t-W+1..t} --f_θ (GCN)--> Z  --GRU--> h_i
  predictor: (h_i, Δ) --g_φ--> ẑ_i(t+Δ)
  objetivo:  A_{t+Δ}       --f_ξ (EMA de f_θ, sin gradiente)--> z̄_i(t+Δ)
  pérdida:   ||norm(ẑ) - norm(z̄)||²  +  regularizador anti-colapso (VICReg)

Δ ∈ {1, 3, 5}: un mismo predictor condicionado por horizonte, al estilo de la
jerarquía de escalas temporales de H-JEPA.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_adj(W: torch.Tensor) -> torch.Tensor:
    """Pesos log, self-loops y normalización simétrica D^-1/2 A D^-1/2."""
    A = torch.log1p(W)
    A = A + torch.eye(A.shape[-1], device=A.device)
    d = A.sum(-1).clamp(min=1e-6).pow(-0.5)
    return d.unsqueeze(-1) * A * d.unsqueeze(-2)


def node_features(Wcum: torch.Tensor, Wrecent: torch.Tensor | None = None,
                  proj_dim=32, seed=0) -> torch.Tensor:
    """Rasgos por nodo: grado, fuerza y una proyección aleatoria FIJA de su
    vecindad (acumulada y reciente). La proyección no se entrena: describe
    "con quién se conecta" cada concepto sin memorizar identidades."""
    deg = (Wcum > 0).float().sum(-1, keepdim=True)
    strength = Wcum.sum(-1, keepdim=True)
    feats = [torch.log1p(deg), torch.log1p(strength)]
    if proj_dim:
        g = torch.Generator().manual_seed(seed)
        R = torch.randn(Wcum.shape[-1], proj_dim, generator=g) / proj_dim ** 0.5
        for M in [Wcum] + ([Wrecent] if Wrecent is not None else []):
            rows = torch.log1p(M)
            rows = rows / rows.sum(-1, keepdim=True).clamp(min=1e-6)
            feats.append(rows @ R * 10)
    return torch.cat(feats, -1)


class GCNEncoder(nn.Module):
    def __init__(self, n_nodes, n_in, id_dim=0, hid=64, out=64):
        super().__init__()
        self.id_dim = id_dim
        self.ids = nn.Embedding(n_nodes, id_dim) if id_dim else None
        self.l1 = nn.Linear(id_dim + n_in, hid)
        self.l2 = nn.Linear(hid, hid)
        self.l3 = nn.Linear(hid, out)
        self.ln = nn.LayerNorm(hid)

    def forward(self, Ahat, X):
        # Ahat: (..., N, N), X: (..., N, n_dyn)
        n = Ahat.shape[-1]
        h = X
        if self.ids is not None:
            h = torch.cat([self.ids.weight.expand(*Ahat.shape[:-2], n, -1), X], -1)
        h = F.gelu(self.ln(Ahat @ self.l1(h)))
        h = F.gelu(Ahat @ self.l2(h)) + h
        return self.l3(h)


class Predictor(nn.Module):
    def __init__(self, dim=64, hid=128, horizons=(1, 3, 5)):
        super().__init__()
        self.horizons = list(horizons)
        self.gru = nn.GRU(dim, hid, batch_first=True)
        self.h_emb = nn.Embedding(len(horizons), hid)
        self.mlp = nn.Sequential(nn.Linear(hid * 2 + dim, hid), nn.GELU(),
                                 nn.Linear(hid, hid), nn.GELU(),
                                 nn.Linear(hid, dim))

    def forward(self, Zseq, h_idx):
        # Zseq: (N, W, D) historia por nodo; h_idx: índice de horizonte
        _, hT = self.gru(Zseq)
        hT = hT[-1]
        he = self.h_emb.weight[h_idx].expand(hT.shape[0], -1)
        last = Zseq[:, -1]
        return last + self.mlp(torch.cat([hT, he, last], -1))  # residual


def vicreg_reg(z, eps=1e-4):
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + eps)
    var_loss = F.relu(1 - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = off.pow(2).sum() / z.shape[1]
    return var_loss, cov_loss


class TemporalGraphJEPA(nn.Module):
    def __init__(self, n_nodes, n_in, dim=64, window=5, horizons=(1, 3, 5), ema=0.99, id_dim=0):
        super().__init__()
        self.window = window
        self.horizons = list(horizons)
        self.ctx = GCNEncoder(n_nodes, n_in, id_dim=id_dim, out=dim)
        self.tgt = copy.deepcopy(self.ctx)
        for p in self.tgt.parameters():
            p.requires_grad_(False)
        self.pred = Predictor(dim, horizons=horizons)
        self.ema = ema

    @torch.no_grad()
    def update_target(self):
        for pc, pt in zip(self.ctx.parameters(), self.tgt.parameters()):
            pt.mul_(self.ema).add_(pc.detach(), alpha=1 - self.ema)

    def encode_window(self, Ahat, X, t):
        """Embeddings de contexto para los años t-W+1..t -> (N, W, D)."""
        sl = slice(t - self.window + 1, t + 1)
        Z = self.ctx(Ahat[sl], X[sl])  # (W, N, D)
        return Z.transpose(0, 1)

    def predict(self, Ahat, X, t, h_idx):
        Zseq = self.encode_window(Ahat, X, t)
        return self.pred(Zseq, h_idx), Zseq

    def loss(self, Ahat, X, t, h_idx, w_var=1.0, w_cov=0.5, mask_rate=0.2):
        delta = self.horizons[h_idx]
        if mask_rate > 0:  # enmascarado de aristas en el contexto (estilo I-JEPA)
            sl = slice(t - self.window + 1, t + 1)
            keep = (torch.rand_like(Ahat[sl]) > mask_rate).float()
            keep = torch.triu(keep, 1)
            keep = keep + keep.transpose(-1, -2) + torch.eye(Ahat.shape[-1])
            Actx = Ahat.clone()
            Actx[sl] = Ahat[sl] * keep / (1 - mask_rate * (1 - torch.eye(Ahat.shape[-1])))
        else:
            Actx = Ahat
        zhat, Zseq = self.predict(Actx, X, t, h_idx)
        with torch.no_grad():
            ztgt = self.tgt(Ahat[t + delta], X[t + delta])
        pred_loss = (F.normalize(zhat, dim=-1) - F.normalize(ztgt, dim=-1)).pow(2).sum(-1).mean()
        v, c = vicreg_reg(Zseq[:, -1])
        return pred_loss + w_var * v + w_cov * c, dict(pred=pred_loss.item(), var=v.item(), cov=c.item())
