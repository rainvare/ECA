"""Robustez de la medición de IA en la investigación (respuesta a revisión externa).

La medida original cuenta un trabajo de la disciplina X como "con IA" si alguno de sus hasta
3 topics pertenece al subcampo Artificial Intelligence (1702). Eso mezcla tres cosas:

  A. IA como objeto de estudio: el tema PRINCIPAL del trabajo es IA y también toca X.
  B. IA como herramienta en X: el tema principal es X y la IA aparece como tema secundario.
  C. Medida original: X entre sus topics e IA entre sus topics (cualquier posición).

Para cada subcampo X y año se descargan de OpenAlex:
  - N_X: trabajos con tema principal en X
  - B_X: trabajos con tema principal en X y algún topic de IA       → penetración "herramienta" = B_X / N_X
  - A_X: trabajos con tema principal IA y algún topic en X          → "objeto" (relativo a N_X)

Si el crecimiento hacia 2030 se mantiene con la definición B (IA usada dentro de la disciplina),
la conclusión no depende de menciones superficiales en trabajos cuyo tema central es la IA.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

BASE = "https://api.openalex.org/works"
AI = "1702"


def _get(params, email, retries=8):
    for k in range(retries):
        try:
            r = requests.get(BASE, params=dict(params, mailto=email), timeout=60)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(min(30, 2 ** k))
    raise RuntimeError(params)


def por_anio(filtro, email):
    j = _get({"filter": filtro, "group_by": "publication_year", "per_page": 200}, email)
    return {int(g["key"]): g["count"] for g in j["group_by"]}


def descargar(ids, email, workers=12):
    jobs = []
    for cid in ids:
        jobs += [(cid, "N", f"primary_topic.subfield.id:{cid}"),
                 (cid, "B", f"primary_topic.subfield.id:{cid},topics.subfield.id:{AI}"),
                 (cid, "A", f"primary_topic.subfield.id:{AI},topics.subfield.id:{cid}")]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda j: (j[0], j[1], por_anio(j[2], email)), jobs))
    return res


def main(email="rainvare@users.noreply.github.com"):
    d = np.load("data/openalex_subfields.npz", allow_pickle=True)
    ids, names = list(d["ids"]), list(d["names"])
    years = list(range(1995, 2026))
    res = descargar(ids, email)
    arr = {k: np.zeros((len(years), len(ids))) for k in "NBA"}
    for cid, k, serie in res:
        for y, v in serie.items():
            if y in years:
                arr[k][years.index(y), ids.index(cid)] = v
    np.savez_compressed("data/openalex_ia_objeto_herramienta.npz", years=np.array(years), ids=np.array(ids),
                        names=np.array(names), **arr)
    print("guardado data/openalex_ia_objeto_herramienta.npz")




# ---------------------------------------------------------------- análisis
def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def inv(x):
    return 1 / (1 + np.exp(-x))


def pendiente(L, t, k=5):
    x = np.arange(k) - (k - 1) / 2
    seg = L[t - k + 1:t + 1]
    return (x[:, None] * (seg - seg.mean(0))).sum(0) / (x ** 2).sum()


def analizar():
    from scipy.stats import spearmanr
    r = np.load("data/openalex_ia_objeto_herramienta.npz", allow_pickle=True)
    d = np.load("data/openalex_subfields.npz", allow_pickle=True)
    tot = np.load("data/openalex_subfield_totals.npz", allow_pickle=True)
    years = list(r["years"])
    ids = list(r["ids"])
    ai = ids.index(AI)
    N, B, A = r["N"], r["B"], r["A"]
    orig = (d["W"][:len(years), ai, :] + 0.5) / (tot["N"][:len(years)] + 1)
    defs = {"original": orig, "herramienta": (B + 0.5) / (N + 1), "objeto": (A + 0.5) / (N + 1)}
    t20, t25, t15 = years.index(2020), years.index(2025), years.index(2015)
    ok = (N[t25] >= 1000)
    ok[ai] = False
    w = N[t25] * ok
    res = {"subcampos": int(ok.sum()), "definiciones": {}}
    q = json.load(open("outputs/ia_backtest.json"))["intervalo_80_logit"]
    proy = {}
    for k, P in defs.items():
        L = logit(P)
        p30 = inv(L[t25] + 5 * pendiente(L, t25))
        proy[k] = p30
        g = lambda arr: float((arr * w).sum() / w.sum() * 100)  # noqa: E731
        # backtest 2020 -> 2025 con la misma curva S
        pred25 = inv(L[t20] + 5 * pendiente(L, t20))
        err = np.median(np.abs(pred25[ok] / P[t25][ok] - 1))
        res["definiciones"][k] = dict(
            pct_2015=g(P[t15]), pct_2020=g(P[t20]), pct_2025=g(P[t25]), proyeccion_2030=g(p30),
            p10_2030=g(inv(L[t25] + 5 * pendiente(L, t25) + q[0])), p90_2030=g(inv(L[t25] + 5 * pendiente(L, t25) + q[1])),
            multiplicador_2020_2025=g(P[t25]) / g(P[t20]), error_backtest_2020_2025=float(err))
    for a_, b_ in [("original", "herramienta"), ("original", "objeto"), ("herramienta", "objeto")]:
        res[f"spearman_2030_{a_}_vs_{b_}"] = float(spearmanr(proy[a_][ok], proy[b_][ok])[0])
        g1 = logit(defs[a_][t25]) - logit(defs[a_][t20])
        g2 = logit(defs[b_][t25]) - logit(defs[b_][t20])
        res[f"spearman_crecimiento_{a_}_vs_{b_}"] = float(spearmanr(g1[ok], g2[ok])[0])
    names = list(r["names"])
    rows = []
    for i in np.where(ok)[0]:
        rows.append(dict(subcampo=names[i], **{f"{k}_{y}": round(float(defs[k][years.index(y), i]) * 100, 3)
                                               for k in defs for y in (2015, 2020, 2025)},
                         **{f"{k}_2030": round(float(proy[k][i]) * 100, 3) for k in defs}))
    pd.DataFrame(rows).to_csv("outputs/robustez_definiciones.csv", index=False)
    json.dump(res, open("outputs/robustez_resultados.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    import sys
    analizar() if "--analizar" in sys.argv else main()
