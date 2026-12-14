"""Proyección con evidencia de la penetración de la IA en cada disciplina.

Penetración  P_X(t) = trabajos de X que también tienen el subcampo IA / trabajos de X
(OpenAlex Topics, subcampo 1702 "Artificial Intelligence").

Se modela en escala logit: una curva S de difusión (logística) es una recta en
logit, así que "tendencia en logit" = extrapolar la curva S de cada disciplina.

Modelos comparados (horizonte 5 años):
  persistencia        L(t+5) = L(t)
  tendencia logit     recta ajustada a los últimos 5 años
  tendencia amort.    la misma pendiente, amortiguada a la mitad
  GBM trayectoria     aprende ΔL de todas las disciplinas con rasgos de su historia
  GBM + H-JEPA        además, rasgos del modelo de mundo latente (acercamiento IA–X)

Evidencia: backtests con origen 2015 (predice 2020) y 2020 (predice 2025),
entrenando cada modelo solo con datos <= origen. Los intervalos de la proyección
2030 salen de los errores observados en esos backtests (intervalos empíricos).
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from .hjepa import discover_clusters
from .hpipeline import cluster_pair_feats, prepare_all, train_hjepa

H = 5
AI_ID = "1702"


def logit(p):
    return np.log(p / (1 - p))


def inv_logit(x):
    return 1 / (1 + np.exp(-x))


def penetration(W, N, ai):
    c = W[:, ai, :].astype(np.float64)
    return (c + 0.5) / (N + 1.0)


def slope(L, t, k=5):
    x = np.arange(k) - (k - 1) / 2
    seg = L[t - k + 1:t + 1]
    return (x[:, None] * (seg - seg.mean(0))).sum(0) / (x ** 2).sum()


def traj_feats(L, N, t, Lai_global):
    s5 = slope(L, t, 5)
    s3 = slope(L, t, 3)
    s10 = slope(L, t, 10) if t >= 9 else s5
    logN = np.log1p(N[t])
    gN = np.log1p(N[t]) - np.log1p(N[t - 5])
    glob = np.full(L.shape[1], slope(Lai_global[:, None], t, 5)[0])
    return np.stack([L[t], s3, s5, s10, s5 - s10, logN, gN, glob], 1)


def jepa_feats(D, labels, cutoff, ai, steps, seed, ts):
    """Rasgos del H-JEPA (entrenado solo con años <= cutoff) para los pares IA–X."""
    hm, B, M, _ = train_hjepa(D, labels, cutoff, steps=steps, seed=seed)
    h_idx = hm.horizons.index(H)
    n = D["Ahat"].shape[-1]
    I = np.full(n, ai)
    J = np.arange(n)
    out = {}
    for t in ts:
        zhat, zcur, chat, ccur = hm.embed(D["Ahat"], D["X"], B, M, t, h_idx)
        zh = zhat / np.linalg.norm(zhat, axis=1, keepdims=True)
        zc = zcur / np.linalg.norm(zcur, axis=1, keepdims=True)
        fut = zh[J] @ zh[ai]
        now = zc[J] @ zc[ai]
        cf = cluster_pair_feats(chat, ccur, labels, I, J)
        out[t] = np.column_stack([fut, now, fut - now, cf])
    return out


def run_origin(L, N, Lg, t0, D=None, ai=None, use_jepa=False, steps=3000, seed=0,
               t_start=10, min_n=1000):
    """Entrena con muestras (t, t+5) con t+5 <= t0 y predice ΔL de t0 a t0+5."""
    train_ts = list(range(t_start, t0 - H + 1))
    jf = None
    if use_jepa:
        labels = discover_clusters(D["E"][t0], D["cum"][t0].numpy(), 26, seed)
        jf = jepa_feats(D, labels, t0, ai, steps, seed, train_ts + [t0])
    Xtr, ytr, wtr = [], [], []
    for t in train_ts:
        ok = (N[t] >= min_n)
        ok[ai] = False
        f = traj_feats(L, N, t, Lg)
        if jf is not None:
            f = np.concatenate([f, jf[t]], 1)
        Xtr.append(f[ok])
        ytr.append((L[t + H] - L[t])[ok])
        wtr.append(np.full(ok.sum(), 1.0 + (t - train_ts[0]) / len(train_ts)))  # más peso a lo reciente
    f0 = traj_feats(L, N, t0, Lg)
    if jf is not None:
        f0 = np.concatenate([f0, jf[t0]], 1)
    gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, max_leaf_nodes=15,
                                        min_samples_leaf=30, l2_regularization=1.0,
                                        random_state=seed)
    gbm.fit(np.concatenate(Xtr), np.concatenate(ytr), sample_weight=np.concatenate(wtr))
    return gbm.predict(f0)


def baselines(L, t0):
    s = slope(L, t0, 5)
    return {"Persistencia": np.zeros(L.shape[1]),
            "Tendencia logit (curva S)": s * H,
            "Tendencia amortiguada": s * H * 0.5}


def metrics(L, N, t0, dL_pred, ai, min_n=1000):
    ok = N[t0] >= min_n
    ok[ai] = False
    if t0 + H < L.shape[0]:
        ok &= N[t0 + H] >= min_n
    true_dL = L[t0 + H] - L[t0]
    P_true = inv_logit(L[t0 + H])
    P_pred = inv_logit(L[t0] + dL_pred)
    k = 20
    top_true = set(np.argsort(-np.where(ok, true_dL, -np.inf))[:k])
    top_pred = set(np.argsort(-np.where(ok, dL_pred, -np.inf))[:k])
    return dict(
        MAE_pp=float(np.mean(np.abs(P_pred - P_true)[ok]) * 100),
        error_relativo_mediano=float(np.median(np.abs(P_pred / P_true - 1)[ok])),
        spearman_crecimiento=float(spearmanr(dL_pred[ok], true_dL[ok])[0]),
        top20_aciertos=len(top_true & top_pred),
        n=int(ok.sum()),
    ), (true_dL - dL_pred)[ok]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/openalex_subfields.npz")
    p.add_argument("--totals", default="data/openalex_subfield_totals.npz")
    p.add_argument("--last-year", type=int, default=2025)
    p.add_argument("--origins", type=int, nargs="+", default=[2015, 2020])
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out-prefix", default="outputs/ia_")
    a = p.parse_args()

    d = np.load(a.data, allow_pickle=True)
    n = np.load(a.totals, allow_pickle=True)
    years = list(d["years"])
    last = years.index(a.last_year)
    W, N = d["W"][:last + 1], n["N"][:last + 1]
    names, field, fnames = d["names"], d["field"], d["field_names"]
    ai = list(d["ids"]).index(AI_ID)
    P = penetration(W, N, ai)
    L = logit(P)
    Lg = logit((W[:, ai, :].sum(1) + 1) / (N.sum(1) + 2))  # penetración global
    D = prepare_all(W, link="lift", min_count=20)

    report = {"backtests": {}}
    residuals = {}
    for oy in a.origins:
        t0 = years.index(oy)
        preds = baselines(L, t0)
        preds["GBM trayectoria"] = np.mean([run_origin(L, N, Lg, t0, ai=ai, seed=s) for s in a.seeds], 0)
        preds["GBM + H-JEPA"] = np.mean([run_origin(L, N, Lg, t0, D, ai, True, a.steps, s)
                                         for s in a.seeds], 0)
        report["backtests"][f"{oy}->{oy + H}"] = {}
        for k, v in preds.items():
            m, res = metrics(L, N, t0, v, ai)
            report["backtests"][f"{oy}->{oy + H}"][k] = {x: round(y, 4) if isinstance(y, float) else y
                                                       for x, y in m.items()}
            residuals.setdefault(k, []).append(res)
            print(oy, f"{k:28s}", {x: round(y, 3) if isinstance(y, float) else y for x, y in m.items()})

    # modelo elegido: menor error relativo mediano promedio en los backtests
    def score(k):
        return np.mean([report["backtests"][b][k]["error_relativo_mediano"] for b in report["backtests"]])
    best = min(residuals, key=score)
    report["modelo_elegido"] = best
    res = np.concatenate(residuals[best])
    q10, q90 = np.quantile(res, [0.10, 0.90])
    report["intervalo_80_logit"] = [round(float(q10), 3), round(float(q90), 3)]
    print("modelo elegido:", best, "intervalo 80% en logit:", q10, q90)

    # proyección desde el último año
    t0 = last
    if best == "GBM trayectoria":
        dL = np.mean([run_origin(L, N, Lg, t0, ai=ai, seed=s) for s in a.seeds], 0)
    elif best == "GBM + H-JEPA":
        dL = np.mean([run_origin(L, N, Lg, t0, D, ai, True, a.steps, s) for s in a.seeds], 0)
    else:
        dL = baselines(L, t0)[best]
    trend = baselines(L, t0)["Tendencia logit (curva S)"]
    rows = []
    for i in range(len(names)):
        if i == ai or N[t0, i] < 1000:
            continue
        rows.append(dict(
            subcampo=names[i], campo=fnames[field[i]],
            trabajos_2025=int(N[t0, i]),
            penetracion_2015=round(float(P[years.index(2015), i]) * 100, 2),
            penetracion_2020=round(float(P[years.index(2020), i]) * 100, 2),
            penetracion_2025=round(float(P[t0, i]) * 100, 2),
            proyeccion_2030=round(float(inv_logit(L[t0, i] + dL[i])) * 100, 2),
            p10_2030=round(float(inv_logit(L[t0, i] + dL[i] + q10)) * 100, 2),
            p90_2030=round(float(inv_logit(L[t0, i] + dL[i] + q90)) * 100, 2),
            curva_S_2030=round(float(inv_logit(L[t0, i] + trend[i])) * 100, 2),
            multiplicador=round(float(inv_logit(L[t0, i] + dL[i]) / P[t0, i]), 2),
        ))
    rows.sort(key=lambda r: -r["proyeccion_2030"])
    with open(a.out_prefix + "proyeccion_2030.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # serie global y por campo para el reporte
    report["global"] = {int(years[t]): round(float(inv_logit(Lg[t])) * 100, 3) for t in range(len(years))}
    json.dump(report, open(a.out_prefix + "backtest.json", "w"), indent=2, ensure_ascii=False)
    print("listo")


if __name__ == "__main__":
    main()
