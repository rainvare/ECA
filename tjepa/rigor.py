"""Validación estadística del H-JEPA (respuesta a revisión externa).

1. Múltiples cortes temporales: se entrena con años <= corte y se evalúa en los 5 años
   siguientes (2012→2017, 2015→2020, 2017→2022, 2019→2024), con 3 semillas.
2. Intervalos de confianza del 95% por bootstrap pareado y estratificado sobre los pares
   candidatos, para la diferencia de AUC entre métodos (con puntajes promediados entre semillas).
3. Precision@K: de los K pares mejor puntuados, cuántos se conectan de verdad.
4. Ablaciones (corte 2017): sin enmascarado, sin rasgos estructurales (con embeddings de ID),
   sin nivel de clusters (JEPA plano).

Salida: outputs/rigor_<etiqueta>.npz (puntajes por par) y outputs/rigor_resultados.json.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .hjepa import cluster_graphs, discover_clusters
from .hpipeline import cluster_pair_feats, gbm, prepare_all, train_hjepa
from .pipeline import candidates, heur_feats, heuristics, pair_feats, train_jepa

DELTA = 5
NEG_RATIO = 20


def _features_hjepa(hm, D, B, M, labels, t, I, J, h_idx):
    zhat, zcur, chat, ccur = hm.embed(D["Ahat"], D["X"], B, M, t, h_idx)
    return np.concatenate([pair_feats(zhat, I, J, zcur), cluster_pair_feats(chat, ccur, labels, I, J)], 1)


def _features_flat(fm, D, t, I, J, h_idx):
    with torch.no_grad():
        fz, fzs = fm.predict(D["Ahat"], D["X"], t, h_idx)
    return pair_feats(fz.numpy(), I, J, fzs[:, -1].numpy())


def run_one(W, years, cutoff_year, seed, variant="completo", steps=3000):
    """Entrena una variante y devuelve los puntajes de prueba por método para el par (corte, semilla)."""
    rng = np.random.default_rng(seed)
    proj = 0 if variant == "sin_rasgos_estructurales" else 32
    D = prepare_all(W, link="lift", min_count=20, proj_dim=proj)
    E = D["E"]
    cutoff = years.index(cutoff_year)
    labels = discover_clusters(E[cutoff], D["cum"][cutoff].numpy(), 26, seed)
    if variant == "sin_clusters":
        fm, _ = train_jepa(D["Ahat"], D["X"], cutoff, steps=steps, seed=seed)
        fm.eval()
        h_idx = fm.horizons.index(DELTA)
        L = fm.window
        feat = lambda t, I, J: _features_flat(fm, D, t, I, J, h_idx)  # noqa: E731
    else:
        hm, B, M, _ = train_hjepa(D, labels, cutoff, steps=steps, seed=seed,
                                  mask_rate=0.0 if variant == "sin_enmascarado" else 0.2,
                                  id_dim=32 if variant == "sin_rasgos_estructurales" else 0)
        h_idx = hm.horizons.index(DELTA)
        L = max(hm.window, hm.cwindow)
        feat = lambda t, I, J: _features_hjepa(hm, D, B, M, labels, t, I, J, h_idx)  # noqa: E731
    tr_m, tr_h, ytr = [], [], []
    for tp in range(L - 1, cutoff - DELTA + 1):
        I, J, y = candidates(E[tp], E[tp + DELTA])
        pos = np.where(y == 1)[0]
        if len(pos) == 0:
            continue
        neg = rng.choice(np.where(y == 0)[0], min(len(pos) * NEG_RATIO, int((y == 0).sum())), replace=False)
        idx = np.concatenate([pos, neg])
        H, _ = heuristics(E[tp])
        tr_m.append(feat(tp, I[idx], J[idx]))
        tr_h.append(heur_feats(H, I[idx], J[idx]))
        ytr.append(y[idx])
    tr_m, tr_h, ytr = np.concatenate(tr_m), np.concatenate(tr_h), np.concatenate(ytr)
    I, J, y = candidates(E[cutoff], E[cutoff + DELTA])
    H, _ = heuristics(E[cutoff])
    te_m, te_h = feat(cutoff, I, J), heur_feats(H, I, J)
    s = {"modelo": gbm(tr_m, ytr, te_m, seed),
         "modelo+heur": gbm(np.concatenate([tr_m, tr_h], 1), ytr, np.concatenate([te_m, te_h], 1), seed)}
    if variant == "completo":
        s["Katz"] = H["Katz"][I, J]
        s["heur"] = gbm(tr_h, ytr, te_h, seed)
    return y, s


def prec_at_k(y, s, k):
    return float(y[np.argsort(-s)[:k]].mean())


def boot_diff(y, a, b, reps=1000, seed=0):
    """Bootstrap estratificado de AUC(a) - AUC(b) sobre los mismos pares."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(reps):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    d = np.array(d)
    return dict(diff=float(roc_auc_score(y, a) - roc_auc_score(y, b)), ic95=[float(np.quantile(d, .025)),
                float(np.quantile(d, .975))], p_menor_o_igual_0=float((d <= 0).mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/openalex_subfields.npz")
    p.add_argument("--fase", choices=["cortes", "ablaciones", "resumen"], required=True)
    p.add_argument("--cortes", type=int, nargs="+", default=[2012, 2015, 2017, 2019])
    p.add_argument("--semillas", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=3000)
    a = p.parse_args()
    d = np.load(a.data, allow_pickle=True)
    years = [int(x) for x in d["years"]]
    W = d["W"]
    t0 = time.time()
    if a.fase == "cortes":
        for c in a.cortes:
            for sd in a.semillas:
                y, s = run_one(W, years, c, sd, "completo", a.steps)
                np.savez_compressed(f"outputs/rigor_corte{c}_s{sd}.npz", y=y, **{k.replace("+", "_mas_"): v for k, v in s.items()})
                print(f"corte {c} semilla {sd} listo ({time.time() - t0:.0f}s)", flush=True)
    elif a.fase == "ablaciones":
        for v in ["sin_enmascarado", "sin_rasgos_estructurales", "sin_clusters"]:
            for sd in a.semillas:
                y, s = run_one(W, years, 2017, sd, v, a.steps)
                np.savez_compressed(f"outputs/rigor_abl_{v}_s{sd}.npz", y=y, **{k.replace("+", "_mas_"): val for k, val in s.items()})
                print(f"{v} semilla {sd} listo ({time.time() - t0:.0f}s)", flush=True)
    else:
        resumen(a.cortes, a.semillas)


NOMBRES = {"Katz": "Katz", "heur": "Heurísticas (GBM)", "modelo": "H-JEPA", "modelo_mas_heur": "H-JEPA + heurísticas"}


def resumen(cortes, semillas):
    out = {"cortes": {}, "ablaciones": {}}
    for c in cortes:
        runs = [np.load(f"outputs/rigor_corte{c}_s{sd}.npz") for sd in semillas]
        y = runs[0]["y"]
        r = {"n_candidatos": int(len(y)), "n_nuevos": int(y.sum()), "metodos": {}}
        avg = {k: np.mean([x[k] for x in runs], 0) for k in NOMBRES}
        for k, nom in NOMBRES.items():
            aucs = [roc_auc_score(y, x[k]) for x in runs]
            r["metodos"][nom] = dict(
                AUC_media=float(np.mean(aucs)), AUC_desvio=float(np.std(aucs)),
                AP=float(average_precision_score(y, avg[k])),
                P_at_10=prec_at_k(y, avg[k], 10), P_at_50=prec_at_k(y, avg[k], 50), P_at_100=prec_at_k(y, avg[k], 100))
        r["base_P"] = float(y.mean())
        r["bootstrap"] = {
            "H-JEPA + heurísticas − Heurísticas (GBM)": boot_diff(y, avg["modelo_mas_heur"], avg["heur"]),
            "H-JEPA − Katz": boot_diff(y, avg["modelo"], avg["Katz"]),
            "H-JEPA − Heurísticas (GBM)": boot_diff(y, avg["modelo"], avg["heur"]),
        }
        out["cortes"][f"{c}→{c + DELTA}"] = r
    try:
        base = [np.load(f"outputs/rigor_corte2017_s{sd}.npz") for sd in semillas]
    except FileNotFoundError:
        base = [np.load(f"outputs/rigor_corte{cortes[0]}_s{sd}.npz") for sd in semillas]
    y = base[0]["y"]
    out["ablaciones"]["H-JEPA completo"] = {
        "AUC_modelo": float(np.mean([roc_auc_score(y, x["modelo"]) for x in base])),
        "AUC_modelo_mas_heur": float(np.mean([roc_auc_score(y, x["modelo_mas_heur"]) for x in base]))}
    for v, nom in [("sin_enmascarado", "Sin enmascarado"), ("sin_rasgos_estructurales", "Sin rasgos estructurales (IDs)"),
                   ("sin_clusters", "Sin nivel de clusters (JEPA plano)")]:
        try:
            rs = [np.load(f"outputs/rigor_abl_{v}_s{sd}.npz") for sd in semillas]
            if len(rs[0]["y"]) != len(y):
                continue
        except FileNotFoundError:
            continue
        out["ablaciones"][nom] = {
            "AUC_modelo": float(np.mean([roc_auc_score(y, x["modelo"]) for x in rs])),
            "AUC_modelo_mas_heur": float(np.mean([roc_auc_score(y, x["modelo_mas_heur"]) for x in rs]))}
    json.dump(out, open("outputs/rigor_resultados.json", "w"), indent=2, ensure_ascii=False)
    for c, r in out["cortes"].items():
        print(f"\n{c}  candidatos={r['n_candidatos']} nuevos={r['n_nuevos']} (P base={r['base_P']:.3f})")
        for nom, m in r["metodos"].items():
            print(f"  {nom:24s} AUC={m['AUC_media']:.3f}±{m['AUC_desvio']:.3f}  AP={m['AP']:.3f}  P@10={m['P_at_10']:.2f} P@50={m['P_at_50']:.2f} P@100={m['P_at_100']:.2f}")
        for k, b in r["bootstrap"].items():
            print(f"  {k:40s} Δ={b['diff']:+.4f}  IC95=[{b['ic95'][0]:+.4f}, {b['ic95'][1]:+.4f}]  p={b['p_menor_o_igual_0']:.3f}")
    print("\nAblaciones (corte 2017):", json.dumps(out["ablaciones"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
