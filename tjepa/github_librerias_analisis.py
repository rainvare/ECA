"""Análisis de librerías de IA por industria, cruces y proyección por cohortes.

Base: repos con al menos un manifiesto (data/github/dependencias_repos.parquet).
  tasa_lib_ia    = % de repos que declaran al menos una librería de IA
  familias       = API de LLM, orquestación/agentes, RAG/vectoriales, ML/DL, visión/voz

Tiempo: cohorte = mes del primer PR de agente del repo. La tasa por cohorte mide si los
proyectos que se suman cada mes incorporan más IA. Backtest: tendencia ajustada con las
cohortes de may–oct 2025 para predecir nov 2025–mar 2026, frente a persistencia.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .github_librerias import LIBRERIAS

FAMS = list(LIBRERIAS)
MESES = [f"2025-{m:02d}" for m in range(5, 13)] + [f"2026-{m:02d}" for m in range(1, 4)]


def load(dep="data/github/dependencias_repos.parquet", act="data/github/aidev_actividad_repo_mes.parquet"):
    d = pd.read_parquet(dep)
    d = d[d["archivos"].map(len) > 0].copy()
    f = d["familias_ia"].map(json.loads)
    d["lib_ia"] = f.map(bool)
    for fam in FAMS:
        d[fam] = f.map(lambda x, fam=fam: fam in x)
    a = pd.read_parquet(act)
    a["repo_id"] = a["repo_id"].astype("int64")
    first = a.groupby("repo_id")["mes"].min().rename("cohorte")
    d["repo_id"] = d["repo_id"].astype("int64")
    d = d.join(first, on="repo_id")
    d["grupo"] = np.where(d["industria"] == "Sin industria identificada", "Referencia (sin industria)", d["industria"])
    return d


def by_industry(d):
    g = d.groupby("grupo")
    t = g[["lib_ia"] + FAMS].mean()
    t["n"] = g.size()
    t["n_ia"] = g["lib_ia"].sum()
    return t.sort_values("lib_ia", ascending=False)


def crosses(d):
    k = d[d["lib_ia"] & (d["grupo"] != "Referencia (sin industria)")]
    pct = k.groupby("grupo")[FAMS].mean()
    base = k[FAMS].mean()
    lift = pct / base
    n = k.groupby("grupo").size()
    return pct, lift, n


def cohort_series(d, min_n=40):
    k = d[d["cohorte"].isin(MESES)]
    tot = k.groupby("cohorte")["lib_ia"].mean().reindex(MESES)
    fam = k.groupby("cohorte")[FAMS].mean().reindex(MESES)
    n = k.groupby("cohorte").size().reindex(MESES)
    return tot, fam, n


def backtest_series(s: pd.Series, n_fit=6):
    t = np.arange(len(s))
    y = np.log(s.clip(lower=1e-4).to_numpy())
    fit, test = slice(0, n_fit), slice(n_fit, None)
    b, a = np.polyfit(t[fit], y[fit], 1)
    pred_tr = np.exp(a + b * t[test])
    pred_p = np.full(len(t[test]), s.iloc[n_fit - 1])
    true = s.iloc[test].to_numpy()
    return dict(persistencia=float(np.median(np.abs(np.log(pred_p / true)))),
                tendencia=float(np.median(np.abs(np.log(pred_tr / true)))),
                pendiente_mensual_ajuste=float(b))


def main():
    d = load()
    t = by_industry(d)
    pct, lift, n = crosses(d)
    tot, fam, nco = cohort_series(d)
    bt = {"Total": backtest_series(tot)}
    for f in FAMS:
        bt[f] = backtest_series(fam[f])
    # tendencia sobre todo el período (para describir, no para proyectar si no pasa el backtest)
    slope_all = {}
    tt = np.arange(len(MESES))
    for name, s in [("Total", tot)] + [(f, fam[f]) for f in FAMS]:
        b, a = np.polyfit(tt, np.log(s.clip(lower=1e-4)), 1)
        slope_all[name] = float(np.exp(b * 12) - 1)  # cambio relativo anualizado
    out = dict(
        repos_con_manifiesto=int(len(d)),
        por_industria=t.round(4).to_dict(orient="index"),
        cohortes=dict(tasa_total=tot.round(4).to_dict(), n=nco.to_dict(),
                      familias=fam.round(4).to_dict()),
        backtest_cohortes=bt, cambio_anualizado_tendencia=slope_all,
    )
    json.dump(out, open("outputs/librerias_resultados.json", "w"), indent=2, ensure_ascii=False)
    t.round(4).to_csv("outputs/librerias_por_industria.csv")
    pct.round(3).assign(n_repos_ia=n).to_csv("outputs/librerias_cruces_pct.csv")
    lift.round(2).to_csv("outputs/librerias_cruces_lift.csv")

    print("repos con manifiesto:", len(d))
    print(t[["lib_ia"] + FAMS + ["n", "n_ia"]].round(3).to_string())
    print("\nCohortes (tasa de repos con librería de IA según el mes en que empezaron a usar agentes):")
    print(pd.DataFrame({"tasa": tot.round(3), "n": nco}).T.to_string())
    print(fam.round(3).to_string())
    print("\nBacktest cohortes (error log mediano):", json.dumps(bt, indent=1))
    print("Cambio anualizado (tendencia de todo el período):", {k: round(v, 2) for k, v in slope_all.items()})
    print("\nCruces (lift ≥ 1.3, al menos 10 repos en la celda):")
    for ind in lift.index:
        for f in FAMS:
            c = pct.loc[ind, f] * n[ind]
            if lift.loc[ind, f] >= 1.3 and c >= 10:
                print(f"  {ind:28s} × {f:28s} lift={lift.loc[ind, f]:.2f}  {pct.loc[ind, f]*100:.0f}% ({int(c)} repos)")


if __name__ == "__main__":
    main()
