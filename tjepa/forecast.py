"""Pronóstico hacia adelante: ¿qué subcampos van a converger en Δ años?

Entrena el H-JEPA con todos los años completos disponibles, ajusta la sonda
H-JEPA + heurísticas con los pares históricos y puntúa todos los pares que hoy
NO están conectados (lift < 1). Escribe un CSV con el ranking.

    python -m tjepa.forecast --data data/openalex_subfields.npz --last-year 2024 \
        --delta 5 --focus "Artificial Intelligence" --out outputs/forecast_2029.csv
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

from .hjepa import discover_clusters
from .hpipeline import cluster_pair_feats, gbm, prepare_all, train_hjepa
from .pipeline import candidates, heur_feats, heuristics, pair_feats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/openalex_subfields.npz")
    p.add_argument("--last-year", type=int, default=2024,
                   help="último año completo (el año en curso suele estar incompleto)")
    p.add_argument("--delta", type=int, default=5, choices=[1, 3, 5])
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--link", default="lift")
    p.add_argument("--min-count", type=int, default=20)
    p.add_argument("--focus", default=None, help="subcampo a destacar, p. ej. 'Artificial Intelligence'")
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--out", default="outputs/forecast.csv")
    a = p.parse_args()

    d = np.load(a.data, allow_pickle=True)
    years = list(d["years"])
    last = years.index(a.last_year)
    W = d["W"][:last + 1]
    names, field = d["names"], d["field"]
    fnames = d["field_names"] if "field_names" in d else None
    D = prepare_all(W, link=a.link, min_count=a.min_count)
    E = D["E"]
    cutoff = last
    rng = np.random.default_rng(0)

    I, J, _ = candidates(E[cutoff], E[cutoff])  # todos los pares hoy sin conexión
    H_now, _ = heuristics(E[cutoff])
    preds = []
    for seed in a.seeds:
        labels = discover_clusters(E[cutoff], D["cum"][cutoff].numpy(), int(field.max() + 1), seed)
        hm, B, M, _ = train_hjepa(D, labels, cutoff, steps=a.steps, seed=seed)
        h_idx = hm.horizons.index(a.delta)
        L = max(hm.window, hm.cwindow)

        def feats(tp, Ii, Jj):
            zhat, zcur, chat, ccur = hm.embed(D["Ahat"], D["X"], B, M, tp, h_idx)
            H, _ = heuristics(E[tp])
            return np.concatenate([pair_feats(zhat, Ii, Jj, zcur),
                                   cluster_pair_feats(chat, ccur, labels, Ii, Jj),
                                   heur_feats(H, Ii, Jj)], 1)

        Xtr, ytr = [], []
        for tp in range(L - 1, cutoff - a.delta + 1):
            Ii, Jj, y = candidates(E[tp], E[tp + a.delta])
            pos = np.where(y == 1)[0]
            neg = rng.choice(np.where(y == 0)[0], min(len(pos) * 20, int((y == 0).sum())), replace=False)
            idx = np.concatenate([pos, neg])
            Xtr.append(feats(tp, Ii[idx], Jj[idx]))
            ytr.append(y[idx])
        preds.append(gbm(np.concatenate(Xtr), np.concatenate(ytr), feats(cutoff, I, J), seed))
        print("semilla", seed, "lista")
    score = np.mean(preds, 0)
    spread = np.std(preds, 0)

    order = np.argsort(-score)
    rows = []
    for r, k in enumerate(order):
        i, j = I[k], J[k]
        rows.append(dict(
            rank=r + 1, subcampo_a=names[i], subcampo_b=names[j],
            campo_a=fnames[field[i]] if fnames is not None else int(field[i]),
            campo_b=fnames[field[j]] if fnames is not None else int(field[j]),
            entre_campos=bool(field[i] != field[j]),
            prob=round(float(score[k]), 4), desvio_semillas=round(float(spread[k]), 4),
            vecinos_comunes=int(H_now["CN"][i, j])))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nTop {a.top} convergencias para ~{a.last_year + a.delta}:")
    for r in rows[:a.top]:
        print(f"{r['rank']:3d}  {r['prob']:.3f}  {r['subcampo_a']}  <->  {r['subcampo_b']}")
    if a.focus:
        foc = [r for r in rows if a.focus in (r["subcampo_a"], r["subcampo_b"])]
        print(f"\n{a.focus}: top 20 de {len(foc)} pares aún no conectados")
        for r in foc[:20]:
            other = r["subcampo_b"] if r["subcampo_a"] == a.focus else r["subcampo_a"]
            print(f"{r['rank']:5d}  {r['prob']:.3f}  {other}")


if __name__ == "__main__":
    main()
