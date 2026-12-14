"""Entrenamiento del JEPA + evaluación por pastcasting.

Regla anti-fuga: todo (JEPA y sonda) se entrena solo con años <= cutoff.
La evaluación predice qué pares de conceptos SIN conexión en el cutoff
se conectan en los Δ años siguientes, que el modelo nunca vio.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .model import TemporalGraphJEPA, node_features, normalize_adj


# ------------------------------------------------------------------ datos
def link_existence(W: np.ndarray, link="count", min_count=1, window=5, tau=1.0):
    """Define cuándo "existe" la conexión i–j en cada año.

    count: co-ocurrencias acumuladas >= min_count (sirve para grafos ralos).
    lift:  en los últimos `window` años, i y j co-ocurren más de lo esperable
           por azar (lift >= tau) y al menos min_count veces. En datos reales
           densos un enlace "nuevo" es entonces una convergencia emergente.
    """
    W = np.asarray(W, dtype=np.float64)
    if link == "count":
        return np.cumsum(W, 0) >= min_count
    T = W.shape[0]
    E = np.zeros(W.shape, dtype=bool)
    for t in range(T):
        S = W[max(0, t - window + 1):t + 1].sum(0)
        r = S.sum(1)
        lift = S * S.sum() / np.maximum(np.outer(r, r), 1)
        E[t] = (lift >= tau) & (S >= min_count)
    return E


def prepare(W: np.ndarray, smooth=3, min_count=1, link="count"):
    W = torch.tensor(W, dtype=torch.float32)
    T = W.shape[0]
    S = torch.stack([W[max(0, t - smooth + 1):t + 1].sum(0) for t in range(T)])
    cum = torch.cumsum(W, 0)
    Ahat = normalize_adj(S)
    X = node_features(cum, S)
    E = link_existence(W.numpy(), link, min_count)
    return Ahat, X, E


# ------------------------------------------------------------ entrenamiento
def train_jepa(Ahat, X, cutoff, steps=1500, lr=2e-3, seed=0, window=5,
               horizons=(1, 3, 5), log_every=250):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N = Ahat.shape[-1]
    m = TemporalGraphJEPA(N, X.shape[-1], window=window, horizons=horizons)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                            lr=lr, weight_decay=1e-4)
    t_min = window - 1
    hist = []
    for step in range(steps):
        h_idx = int(rng.integers(len(horizons)))
        delta = horizons[h_idx]
        t = int(rng.integers(t_min, cutoff - delta + 1))  # t+Δ <= cutoff
        loss, parts = m.loss(Ahat, X, t, h_idx)
        opt.zero_grad()
        loss.backward()
        opt.step()
        m.update_target()
        if step % log_every == 0 or step == steps - 1:
            hist.append(dict(step=step, **parts))
    return m, hist


# --------------------------------------------------------------- heurísticas
def heuristics(E_t: np.ndarray):
    A = E_t.astype(np.float64)
    np.fill_diagonal(A, 0)
    deg = A.sum(1)
    cn = A @ A
    inv = np.where(deg > 1, 1 / np.log(np.maximum(deg, 2)), 0)
    aa = (A * inv) @ A
    pa = np.outer(deg, deg)
    union = deg[:, None] + deg[None, :] - cn
    jac = np.where(union > 0, cn / np.maximum(union, 1), 0)
    # Katz truncado (caminos de largo 2..4)
    A2 = cn
    A3 = A2 @ A
    A4 = A3 @ A
    katz = 0.05 * A2 + 0.05 ** 2 * A3 + 0.05 ** 3 * A4
    return dict(CN=cn, AdamicAdar=aa, PrefAttach=pa, Jaccard=jac, Katz=katz), A


def pair_feats(Z, I, J, Zcur=None):
    Z = F.normalize(torch.as_tensor(Z), dim=-1).numpy()
    cos = (Z[I] * Z[J]).sum(1, keepdims=True)
    feats = [Z[I] * Z[J], np.abs(Z[I] - Z[J]), cos]
    if Zcur is not None:  # cuánto se "acercan" i y j según el predictor
        Zc = F.normalize(torch.as_tensor(Zcur), dim=-1).numpy()
        feats.append(cos - (Zc[I] * Zc[J]).sum(1, keepdims=True))
    return np.concatenate(feats, 1)


def field_trend(E, t, field, lookback=5):
    """Baseline interpretable: crecimiento reciente de enlaces entre los campos
    (ancestro nivel 0 en OpenAlex) de i y j, normalizado por tamaño."""
    K = field.max() + 1
    M = np.eye(K)[field]
    now = M.T @ E[t].astype(float) @ M
    before = M.T @ E[t - lookback].astype(float) @ M
    size = np.outer(M.sum(0), M.sum(0))
    growth = (now - before) / size
    return growth[field][:, field]


def heur_feats(H, I, J):
    return np.stack([np.log1p(H["CN"][I, J]), H["AdamicAdar"][I, J],
                     np.log1p(H["PrefAttach"][I, J]), H["Jaccard"][I, J],
                     np.log1p(H["Katz"][I, J] * 100)], 1)


def candidates(E_t, E_future):
    N = E_t.shape[0]
    iu = np.triu_indices(N, 1)
    mask = ~E_t[iu]
    I, J = iu[0][mask], iu[1][mask]
    y = E_future[I, J].astype(int)
    return I, J, y


# --------------------------------------------------------------- evaluación
@torch.no_grad()
def embeddings(m, Ahat, X, t, h_idx):
    m.eval()
    zhat, Zseq = m.predict(Ahat, X, t, h_idx)
    return zhat.numpy(), Zseq[:, -1].numpy()


def evaluate(m, Ahat, X, E, cutoff, seed=0, neg_ratio=20, field=None):
    rng = np.random.default_rng(seed)
    results = {}
    T = E.shape[0]
    for h_idx, delta in enumerate(m.horizons):
        if cutoff + delta >= T:
            continue
        # ---- datos de entrenamiento de la sonda (solo años <= cutoff)
        tr = {"jepa": [], "persist": [], "heur": [], "y": []}
        for tp in range(m.window - 1, cutoff - delta + 1):
            I, J, y = candidates(E[tp], E[tp + delta])
            pos = np.where(y == 1)[0]
            if len(pos) == 0:
                continue
            neg = rng.choice(np.where(y == 0)[0], min(len(pos) * neg_ratio, (y == 0).sum()), replace=False)
            idx = np.concatenate([pos, neg])
            zhat, zcur = embeddings(m, Ahat, X, tp, h_idx)
            H, _ = heuristics(E[tp])
            tr["jepa"].append(pair_feats(zhat, I[idx], J[idx], zcur))
            tr["persist"].append(pair_feats(zcur, I[idx], J[idx]))
            tr["heur"].append(heur_feats(H, I[idx], J[idx]))
            tr["y"].append(y[idx])
        tr = {k: np.concatenate(v) for k, v in tr.items()}

        # ---- conjunto de prueba: cutoff -> cutoff+Δ (nunca visto)
        I, J, y = candidates(E[cutoff], E[cutoff + delta])
        zhat, zcur = embeddings(m, Ahat, X, cutoff, h_idx)
        H, A = heuristics(E[cutoff])
        far = (H["CN"][I, J] == 0)  # sin vecinos comunes: "salto lejano"
        te = {"jepa": pair_feats(zhat, I, J, zcur), "persist": pair_feats(zcur, I, J),
              "heur": heur_feats(H, I, J)}

        scores = {}
        for name in ["CN", "AdamicAdar", "PrefAttach", "Katz"]:
            scores[name] = H[name][I, J]

        def fit(keys, nonlinear=False):
            Xtr = np.concatenate([tr[k] for k in keys], 1)
            Xte = np.concatenate([te[k] for k in keys], 1)
            if nonlinear:
                clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                     max_leaf_nodes=15, l2_regularization=1.0,
                                                     random_state=seed)
                clf.fit(Xtr, tr["y"])
                return clf.predict_proba(Xte)[:, 1]
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(max_iter=2000, C=0.5)
            clf.fit(sc.transform(Xtr), tr["y"])
            return clf.predict_proba(sc.transform(Xte))[:, 1]

        if field is not None:
            scores["Tendencia entre campos"] = field_trend(E, cutoff, field)[I, J]
        scores["Heurísticas (LR)"] = fit(["heur"])
        scores["Embedding actual (sin predictor)"] = fit(["persist"])
        scores["JEPA (predicho)"] = fit(["jepa"])
        scores["JEPA + heurísticas"] = fit(["jepa", "heur"])
        scores["Heurísticas (GBM)"] = fit(["heur"], nonlinear=True)
        scores["JEPA (GBM)"] = fit(["jepa"], nonlinear=True)
        scores["JEPA + heurísticas (GBM)"] = fit(["jepa", "heur"], nonlinear=True)

        res = {"n_candidatos": int(len(y)), "n_nuevos": int(y.sum()),
               "n_nuevos_lejanos": int(y[far].sum()), "metodos": {}}
        for k, s in scores.items():
            r = {"AUC": roc_auc_score(y, s), "AP": average_precision_score(y, s)}
            if y[far].sum() > 0 and (1 - y[far]).sum() > 0:
                r["AUC_lejanos"] = roc_auc_score(y[far], s[far])
                r["AP_lejanos"] = average_precision_score(y[far], s[far])
            k_top = max(1, int(y.sum()))
            top = np.argsort(-s)[:k_top]
            r["Precision@k"] = float(y[top].mean())
            res["metodos"][k] = {a: round(float(b), 4) for a, b in r.items()}
        res["base_AP"] = round(float(y.mean()), 4)
        res["base_AP_lejanos"] = round(float(y[far].mean()), 4) if far.any() else None
        results[f"Δ={delta}"] = res
    return results


def run(npz_path, cutoff_year, steps=1500, seed=0, out_json=None, min_count=1, link="count"):
    d = np.load(npz_path, allow_pickle=True)
    years = d["years"]
    cutoff = int(np.where(years == cutoff_year)[0][0])
    Ahat, X, E = prepare(d["W"], min_count=min_count, link=link)
    t0 = time.time()
    m, hist = train_jepa(Ahat, X, cutoff, steps=steps, seed=seed)
    res = evaluate(m, Ahat, X, E, cutoff, seed=seed, field=d["field"] if "field" in d else None)
    out = dict(data=npz_path, cutoff=int(cutoff_year), seed=seed, steps=steps,
               train_seconds=round(time.time() - t0, 1), train_log=hist, results=res)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
    return out, m


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/synthetic_s0.npz")
    p.add_argument("--cutoff", type=int, default=2017)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/results.json")
    p.add_argument("--min-count", type=int, default=1,
                   help="co-ocurrencias acumuladas mínimas para considerar que existe el enlace")
    p.add_argument("--link", choices=["count", "lift"], default="count")
    a = p.parse_args()
    out, _ = run(a.data, a.cutoff, a.steps, a.seed, a.out, a.min_count, a.link)
    print("pérdidas:", out["train_log"][0], "->", out["train_log"][-1])
    for h, r in out["results"].items():
        print(f"\n{h}  candidatos={r['n_candidatos']} nuevos={r['n_nuevos']} lejanos={r['n_nuevos_lejanos']}  base AP={r['base_AP']}")
        for k, v in r["metodos"].items():
            print(f"  {k:34s} " + "  ".join(f"{a}={b:.3f}" for a, b in v.items()))
