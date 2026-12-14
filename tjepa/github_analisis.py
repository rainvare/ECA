"""Análisis de cruces IA × industria y proyección validada (AIDev v5).

Entradas (de tjepa/github_cruces.py):
  data/github/aidev_repos_clasificados.parquet   industria, ia_producto, app_* por repo
  data/github/aidev_actividad_repo_mes.parquet   PRs de agentes por repo y mes

Medidas por industria y mes (solo repos con industria identificada):
  participación   = repos activos de la industria / repos activos clasificados
  tasa_ia         = de los repos activos de la industria, % que construye IA en el producto

Proyección: tendencia log-lineal de la participación y la tasa de IA.
Validación: se ajusta con mayo–octubre 2025 y se predice noviembre 2025–marzo 2026;
se compara con persistencia. Los intervalos salen de los errores del backtest.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

MESES = [f"2025-{m:02d}" for m in range(5, 13)] + [f"2026-{m:02d}" for m in range(1, 4)]
TRAIN, TEST = MESES[:6], MESES[6:]


def load(repos="data/github/aidev_repos_clasificados.parquet",
         act="data/github/aidev_actividad_repo_mes.parquet"):
    cl = pd.read_parquet(repos)
    a = pd.read_parquet(act)
    a["repo_id"] = a["repo_id"].astype("int64")
    cl.index = cl.index.astype("int64")
    a = a[a["mes"].isin(MESES)].join(cl, on="repo_id", how="inner")
    return cl, a


def monthly(a):
    k = a[a["industria"] != "Sin industria identificada"]
    n_ind = k.groupby(["mes", "industria"]).size().unstack(fill_value=0).reindex(MESES)
    share = n_ind.div(n_ind.sum(1), axis=0)
    ia = k.groupby(["mes", "industria"])["ia_producto"].mean().unstack().reindex(MESES)
    return n_ind, share, ia


def loglin_forecast(series: pd.DataFrame, fit_months, horizon_months):
    """Ajusta log(y) ~ a + b·t por columna con los meses de ajuste y proyecta."""
    t_fit = np.array([MESES.index(m) if m in MESES else None for m in fit_months], float)
    out = {}
    for c in series.columns:
        y = np.log(series.loc[fit_months, c].clip(lower=1e-4).to_numpy())
        b, a = np.polyfit(t_fit, y, 1)
        out[c] = {h: float(np.exp(a + b * h)) for h in horizon_months}
    return out


def backtest(series: pd.DataFrame):
    t_test = [MESES.index(m) for m in TEST]
    trend = loglin_forecast(series, TRAIN, t_test)
    last = series.loc[TRAIN[-1]]
    true = series.loc[TEST]
    rows = {}
    for name, pred in [("Persistencia", {c: {h: float(last[c]) for h in t_test} for c in series}),
                       ("Tendencia log-lineal", trend),
                       ("Tendencia amortiguada (50%)",
                        {c: {h: float(np.sqrt(trend[c][h] * last[c])) for h in t_test} for c in series})]:
        P = pd.DataFrame({c: [pred[c][h] for h in t_test] for c in series}, index=TEST)
        err = (np.log(P.clip(lower=1e-4)) - np.log(true.clip(lower=1e-4)))
        chg_pred = np.log(P.iloc[-1].clip(lower=1e-4) / last.clip(lower=1e-4))
        chg_true = np.log(true.iloc[-1].clip(lower=1e-4) / last.clip(lower=1e-4))
        rows[name] = dict(
            error_log_mediano=float(np.median(np.abs(err.to_numpy()))),
            MAE_relativo=float(np.mean(np.abs(P.to_numpy() / true.to_numpy() - 1))),
            spearman_cambio=float(spearmanr(chg_pred, chg_true)[0]) if name != "Persistencia" else None,
            residuos=err.to_numpy().ravel().tolist())
    return rows


def cruces(cl):
    k = cl[(cl["industria"] != "Sin industria identificada") & cl["ia_producto"]]
    apps = [c for c in cl.columns if c.startswith("app_")]
    M = k.groupby("industria")[apps].sum()
    M.columns = [c[4:] for c in apps]
    n = k.groupby("industria").size()
    pct = M.div(n, axis=0)
    base = k[apps].mean()
    base.index = [c[4:] for c in apps]
    lift = pct / base
    return M, pct, lift, n


def main():
    cl, a = load()
    n_ind, share, ia = monthly(a)
    tot_ia = cl.loc[cl["industria"] != "Sin industria identificada"].groupby("industria")["ia_producto"].agg(["mean", "size"])
    bt_share = backtest(share)
    bt_ia = backtest(ia.fillna(ia.mean()))
    best_share = min(bt_share, key=lambda k: bt_share[k]["error_log_mediano"])
    best_ia = min(bt_ia, key=lambda k: bt_ia[k]["error_log_mediano"])

    # proyección a marzo 2027 (12 meses) con todo el período
    h27 = MESES.index("2026-03") + 12

    def project(series, best, bt):
        res = np.array(bt[best]["residuos"])
        q10, q90 = np.quantile(res, [0.1, 0.9])
        if best == "Persistencia":
            pt = {c: float(series.iloc[-1][c]) for c in series}
        else:
            tr = loglin_forecast(series, MESES, [h27])
            pt = {c: tr[c][h27] for c in series}
            if best.startswith("Tendencia amortiguada"):
                pt = {c: float(np.sqrt(pt[c] * series.iloc[-1][c])) for c in series}
        # el error crece con el horizonte: escala sqrt(12/5) respecto del backtest de 5 meses
        s = np.sqrt(12 / 5)
        return {c: dict(actual=float(series.iloc[-1][c]), proyeccion=pt[c],
                        p10=pt[c] * float(np.exp(q10 * s)), p90=pt[c] * float(np.exp(q90 * s)))
                for c in series}

    proj_share = project(share, best_share, bt_share)
    proj_ia = project(ia.fillna(ia.mean()), best_ia, bt_ia)
    M, pct, lift, n = cruces(cl)

    out = dict(
        repos_clasificados=int((cl["industria"] != "Sin industria identificada").sum()),
        repos_total=int(len(cl)),
        backtest_participacion={k: {x: y for x, y in v.items() if x != "residuos"} for k, v in bt_share.items()},
        backtest_tasa_ia={k: {x: y for x, y in v.items() if x != "residuos"} for k, v in bt_ia.items()},
        modelo_participacion=best_share, modelo_tasa_ia=best_ia,
        proyeccion_participacion_2027_03=proj_share, proyeccion_tasa_ia_2027_03=proj_ia,
        tasa_ia_total=tot_ia.round(4).to_dict(orient="index"),
    )
    json.dump(out, open("outputs/github_resultados.json", "w"), indent=2, ensure_ascii=False)
    share.round(4).to_csv("outputs/github_participacion_mensual.csv")
    ia.round(4).to_csv("outputs/github_tasa_ia_mensual.csv")
    lift.round(2).assign(n_repos_ia=n).to_csv("outputs/github_cruces_lift.csv")
    pct.round(3).to_csv("outputs/github_cruces_pct.csv")

    print("clasificados:", out["repos_clasificados"], "de", out["repos_total"])
    print("\nBacktest participación:", json.dumps(out["backtest_participacion"], indent=1))
    print("Backtest tasa IA:", json.dumps(out["backtest_tasa_ia"], indent=1))
    print("\nTasa de IA en el producto por industria (todo el período):")
    print(tot_ia.sort_values("mean", ascending=False).round(3).to_string())
    print("\nProyección participación (marzo 2027):")
    for c, v in sorted(proj_share.items(), key=lambda x: -x[1]["proyeccion"] / max(x[1]["actual"], 1e-6)):
        print(f"  {c:30s} {v['actual']*100:5.2f}% -> {v['proyeccion']*100:5.2f}% [{v['p10']*100:.2f}-{v['p90']*100:.2f}]")
    print("\nProyección tasa IA en producto (marzo 2027):")
    for c, v in sorted(proj_ia.items(), key=lambda x: -x[1]["proyeccion"]):
        print(f"  {c:30s} {v['actual']*100:5.1f}% -> {v['proyeccion']*100:5.1f}% [{v['p10']*100:.1f}-{v['p90']*100:.1f}]")
    print("\nCruces (lift > 1.5, al menos 10 repos):")
    for ind in lift.index:
        for app in lift.columns:
            if lift.loc[ind, app] >= 1.5 and M.loc[ind, app] >= 10:
                print(f"  {ind:28s} × {app:32s} lift={lift.loc[ind, app]:.1f}  ({int(M.loc[ind, app])} repos, {pct.loc[ind, app]*100:.0f}% de los repos con IA)")


if __name__ == "__main__":
    main()
