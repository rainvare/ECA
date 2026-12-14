"""Repite generación + entrenamiento + pastcasting con varias semillas y resume."""
from __future__ import annotations

import json

import numpy as np

from .pipeline import run
from .synthetic import generate

KEYS = ["Katz", "Heurísticas (GBM)", "Tendencia entre campos",
        "Embedding actual (sin predictor)", "JEPA (predicho)",
        "JEPA + heurísticas (GBM)"]
METRICS = ["AUC", "AP", "AUC_lejanos", "AP_lejanos"]


def main(seeds=(0, 1, 2), steps=3000, cutoff=2017, out="outputs/multiseed.json"):
    runs = []
    for s in seeds:
        path = f"data/synthetic_s{s}.npz"
        np.savez_compressed(path, **generate(seed=s))
        o, _ = run(path, cutoff, steps=steps, seed=s, out_json=f"outputs/results_s{s}.json")
        runs.append(o["results"])
        print("semilla", s, "lista")
    summary = {}
    for h in runs[0]:
        summary[h] = {}
        for k in KEYS:
            summary[h][k] = {}
            for m in METRICS:
                vals = [r[h]["metodos"][k].get(m) for r in runs if m in r[h]["metodos"][k]]
                summary[h][k][m] = [round(float(np.mean(vals)), 3), round(float(np.std(vals)), 3)]
    json.dump(summary, open(out, "w"), indent=2, ensure_ascii=False)
    for h, d in summary.items():
        print("\n" + h)
        for k, v in d.items():
            print(f"  {k:34s} " + "  ".join(f"{m}={a:.3f}±{b:.3f}" for m, (a, b) in v.items()))


if __name__ == "__main__":
    main()
