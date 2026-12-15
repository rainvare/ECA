"""Entrenamiento y pastcasting del H-JEPA, comparado con el JEPA plano y baselines.

Misma regla anti-fuga: clusters, JEPAs y sondas usan solo años <= cutoff.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .hjepa import HierarchicalGraphJEPA, cluster_graphs, discover_clusters
from .model import node_features, normalize_adj
from .pipeline import (candidates, link_existence, field_trend, heur_feats, heuristics, pair_feats,
                       train_jepa)


def prepare_all(W, smooth=3, min_count=1, link="count", proj_dim=32):
    E = link_existence(W, link, min_count)
    W = torch.tensor(W, dtype=torch.float32)
    T = W.shape[0]
    S = torch.stack([W[max(0, t - smooth + 1):t + 1].sum(0) for t in range(T)])
    cum = torch.cumsum(W, 0)
    return dict(S=S, cum=cum, Ahat=normalize_adj(S), X=node_features(cum, S, proj_dim=proj_dim),
                E=E)


def train_hjepa(D, labels, cutoff, steps=3000, lr=2e-3, seed=0, log_every=500, mask_rate=0.2, id_dim=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    B, M = cluster_graphs(D["S"], labels)
    N = D["Ahat"].shape[-1]
    m = HierarchicalGraphJEPA(N, D["X"].shape[-1], labels, id_dim=id_dim)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr,
                            weight_decay=1e-4)
    L = max(m.window, m.cwindow)
    hist = []
    for step in range(steps):
        h_idx = int(rng.integers(len(m.horizons)))
        t = int(rng.integers(L - 1, cutoff - m.horizons[h_idx] + 1))
        loss, parts = m.loss(D["Ahat"], D["X"], B, M, t, h_idx, mask_rate=mask_rate)
        opt.zero_grad()
        loss.backward()
        opt.step()
        m.update_target()
        if step % log_every == 0 or step == steps - 1:
            hist.append(dict(step=step, **parts))
    return m, B, M, hist


def cluster_pair_feats(chat, ccur, labels, I, J):
    ch = F.normalize(torch.as_tensor(chat), dim=-1).numpy()
    cc = F.normalize(torch.as_tensor(ccur), dim=-1).numpy()
    ci, cj = labels[I], labels[J]
    fut = (ch[ci] * ch[cj]).sum(1)
    now = (cc[ci] * cc[cj]).sum(1)
    return np.stack([fut, now, fut - now, (ci == cj).astype(float)], 1)


def gbm(Xtr, ytr, Xte, seed):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         l2_regularization=1.0, random_state=seed)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def evaluate(D, cutoff, hm, B, M, labels, flat=None, field=None, seed=0, neg_ratio=20):
    rng = np.random.default_rng(seed)
    E = D["E"]
    T = E.shape[0]
    L = max(hm.window, hm.cwindow)
    out = {}
    for h_idx, delta in enumerate(hm.horizons):
        if cutoff + delta >= T:
            continue

        def feats(tp, I, J):
            f = {}
            zhat, zcur, chat, ccur = hm.embed(D["Ahat"], D["X"], B, M, tp, h_idx)
            f["hnode"] = pair_feats(zhat, I, J, zcur)
            f["hclus"] = cluster_pair_feats(chat, ccur, labels, I, J)
            if flat is not None:
                with torch.no_grad():
                    fz, fzs = flat.predict(D["Ahat"], D["X"], tp, h_idx)
                f["flat"] = pair_feats(fz.numpy(), I, J, fzs[:, -1].numpy())
            H, _ = heuristics(E[tp])
            f["heur"] = heur_feats(H, I, J)
            return f, H

        tr, ytr = {}, []
        for tp in range(L - 1, cutoff - delta + 1):
            I, J, y = candidates(E[tp], E[tp + delta])
            pos = np.where(y == 1)[0]
            if len(pos) == 0:
                continue
            neg = rng.choice(np.where(y == 0)[0], min(len(pos) * neg_ratio, int((y == 0).sum())),
                             replace=False)
            idx = np.concatenate([pos, neg])
            f, _ = feats(tp, I[idx], J[idx])
            for k, v in f.items():
                tr.setdefault(k, []).append(v)
            ytr.append(y[idx])
        tr = {k: np.concatenate(v) for k, v in tr.items()}
        ytr = np.concatenate(ytr)

        I, J, y = candidates(E[cutoff], E[cutoff + delta])
        te, H = feats(cutoff, I, J)
        far = H["CN"][I, J] == 0

        def fit(keys):
            return gbm(np.concatenate([tr[k] for k in keys], 1), ytr,
                       np.concatenate([te[k] for k in keys], 1), seed)

        scores = {"Katz": H["Katz"][I, J],
                  "Tendencia entre clusters (sin etiquetas)": field_trend(E, cutoff, labels)[I, J]}
        if field is not None:
            scores["Tendencia entre campos (etiquetas reales)"] = field_trend(E, cutoff, field)[I, J]
        scores["Heurísticas (GBM)"] = fit(["heur"])
        if flat is not None:
            scores["JEPA plano"] = fit(["flat"])
            scores["JEPA plano + heurísticas"] = fit(["flat", "heur"])
        scores["H-JEPA"] = fit(["hnode", "hclus"])
        scores["H-JEPA + heurísticas"] = fit(["hnode", "hclus", "heur"])

        res = {"n_nuevos": int(y.sum()), "n_nuevos_lejanos": int(y[far].sum()), "metodos": {}}
        if field is not None:
            res["n_nuevos_entre_campos"] = int(y[field[I] != field[J]].sum())
        for k, s in scores.items():
            r = {"AUC": roc_auc_score(y, s), "AP": average_precision_score(y, s)}
            if 0 < y[far].sum() < far.sum() and y[far].sum() >= 5:
                r["AUC_lejanos"] = roc_auc_score(y[far], s[far])
                r["AP_lejanos"] = average_precision_score(y[far], s[far])
            if field is not None:  # saltos entre campos distintos (análogo imprenta -> 3D)
                cross = field[I] != field[J]
                if y[cross].sum() >= 5:
                    r["AUC_entre_campos"] = roc_auc_score(y[cross], s[cross])
                    r["AP_entre_campos"] = average_precision_score(y[cross], s[cross])
            res["metodos"][k] = {a: round(float(b), 4) for a, b in r.items()}
        out[f"Δ={delta}"] = res
    return out


def cluster_purity(labels, field):
    tot = 0
    for c in np.unique(labels):
        tot += np.bincount(field[labels == c]).max()
    return tot / len(labels)


def run(npz, cutoff_year, k=None, steps=3000, seed=0, min_count=1, with_flat=True,
        out_json=None, link="count"):
    d = np.load(npz, allow_pickle=True)
    years = d["years"]
    cutoff = int(np.where(years == cutoff_year)[0][0])
    D = prepare_all(d["W"], min_count=min_count, link=link)
    field = d["field"] if "field" in d else None
    if k is None:
        k = int(field.max() + 1) if field is not None else 12
    labels = discover_clusters(D["E"][cutoff], D["cum"][cutoff].numpy(), k, seed)
    t0 = time.time()
    hm, B, M, hist = train_hjepa(D, labels, cutoff, steps=steps, seed=seed)
    flat = None
    if with_flat:
        flat, _ = train_jepa(D["Ahat"], D["X"], cutoff, steps=steps, seed=seed)
        flat.eval()
    res = evaluate(D, cutoff, hm, B, M, labels, flat, field, seed)
    info = dict(data=npz, cutoff=cutoff_year, k=k, link=link, min_count=min_count, seed=seed, steps=steps,
                seconds=round(time.time() - t0, 1), train_log=hist, results=res)
    if field is not None:
        info["pureza_clusters_vs_campos"] = round(float(cluster_purity(labels, field)), 3)
    if out_json:
        json.dump(info, open(out_json, "w"), indent=2, ensure_ascii=False)
    return info, hm, labels


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/synthetic_s0.npz")
    p.add_argument("--cutoff", type=int, default=2017)
    p.add_argument("--k", type=int, default=None, help="n° de clusters (default: n° de campos)")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-count", type=int, default=1)
    p.add_argument("--no-flat", action="store_true")
    p.add_argument("--link", choices=["count", "lift"], default="count")
    p.add_argument("--out", default="outputs/hjepa_results.json")
    a = p.parse_args()
    info, _, _ = run(a.data, a.cutoff, a.k, a.steps, a.seed, a.min_count, not a.no_flat, a.out, a.link)
    print("pérdidas:", info["train_log"][0], "->", info["train_log"][-1])
    if "pureza_clusters_vs_campos" in info:
        print("pureza de clusters vs campos reales:", info["pureza_clusters_vs_campos"])
    for h, r in info["results"].items():
        print(f"\n{h}  nuevos={r['n_nuevos']} lejanos={r['n_nuevos_lejanos']} entre_campos={r.get('n_nuevos_entre_campos')}")
        for k, v in r["metodos"].items():
            print(f"  {k:42s} " + "  ".join(f"{a}={b:.3f}" for a, b in v.items()))
