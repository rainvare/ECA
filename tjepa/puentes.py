"""Explica cada convergencia pronosticada: qué disciplinas puente la impulsan.

Para un par (i, j) que hoy no está conectado, una disciplina puente k está conectada con las dos
(lift ≥ 1 en los últimos 5 años) y su vínculo con ellas se viene fortaleciendo. También se informa
cuánto se acercó el propio par: su lift actual frente al de cinco años antes.

    python -m tjepa.puentes --top 3000
Escribe outputs/forecast_2029_puentes.csv (el ranking del H-JEPA más las columnas explicativas).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def lift_ventana(W, t, window=5):
    S = W[max(0, t - window + 1):t + 1].sum(0).astype(np.float64)
    r = S.sum(1)
    return S * S.sum() / np.maximum(np.outer(r, r), 1), S


def explicar(W, names, pares, t, antes=5, k=3, min_count=20):
    L, S = lift_ventana(W, t)
    L0, _ = lift_ventana(W, t - antes)
    con = (L >= 1) & (S >= min_count)
    np.fill_diagonal(con, False)
    idx = {n: i for i, n in enumerate(names)}
    filas = []
    for a, b in pares:
        i, j = idx[a], idx[b]
        comunes = np.where(con[i] & con[j])[0]
        comunes = comunes[(comunes != i) & (comunes != j)]
        if len(comunes):
            fuerza = np.sqrt(L[i, comunes] * L[j, comunes])
            crec = np.sqrt(L[i, comunes] / np.maximum(L0[i, comunes], 1e-3) * L[j, comunes] / np.maximum(L0[j, comunes], 1e-3))
            orden = np.argsort(-(np.log(fuerza) + 0.5 * np.log(crec)))[:k]
            puentes = [names[c] for c in comunes[orden]]
        else:
            puentes = []
        filas.append({"lift_actual": round(float(L[i, j]), 3), "lift_hace_5": round(float(L0[i, j]), 3),
                      "n_puentes": int(len(comunes)), "puentes": "; ".join(puentes)})
    return pd.DataFrame(filas)


def frase(r):
    pct, pct0 = r.lift_actual * 100, r.lift_hace_5 * 100
    tend = "subió" if pct > pct0 * 1.05 else ("bajó" if pct < pct0 * 0.95 else "se mantuvo")
    s = (f"Hoy co-ocurren al {pct:.0f}% de lo esperable por azar ({tend} desde {pct0:.0f}% hace cinco años). ")
    if r.puentes:
        s += f"Las acercan {r.n_puentes} disciplinas conectadas con ambas; las más fuertes: {r.puentes.replace('; ', ', ')}."
    else:
        s += "No hay disciplinas conectadas con ambas: sería un salto lejano."
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/openalex_subfields.npz")
    p.add_argument("--forecast", default="outputs/forecast_2029.csv")
    p.add_argument("--ultimo", type=int, default=2024)
    p.add_argument("--top", type=int, default=3000)
    p.add_argument("--out", default="outputs/forecast_2029_puentes.csv")
    a = p.parse_args()
    d = np.load(a.data, allow_pickle=True)
    years = [int(y) for y in d["years"]]
    names = [str(x) for x in d["names"]]
    f = pd.read_csv(a.forecast).head(a.top)
    e = explicar(d["W"], names, zip(f.subcampo_a, f.subcampo_b), years.index(a.ultimo))
    f = pd.concat([f.reset_index(drop=True), e], axis=1)
    f["explicacion"] = [frase(r) for r in f.itertuples()]
    f.to_csv(a.out, index=False)
    print(f[["rank", "subcampo_a", "subcampo_b", "explicacion"]].head(5).to_string())


if __name__ == "__main__":
    main()
