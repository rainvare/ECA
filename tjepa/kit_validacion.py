"""Kit de validación experta a ciegas de las convergencias pronosticadas.

Toma las primeras predicciones de tres métodos para ~2029 (Katz, GBM con heurísticas
clásicas y H-JEPA + heurísticas, este último leído de outputs/forecast_2029.csv), las
mezcla sin indicar de qué método viene cada par y escribe:

    validacion/pares_a_evaluar.csv   lo que ven los especialistas (sin método ni puntaje)
    validacion/clave_metodos.csv     qué método propuso cada par: NO se sube al repositorio
                                     (está en .gitignore); se publica solo su huella SHA-256
    validacion/huella_clave.txt      la huella, para demostrar después que la clave no cambió
    validacion/INSTRUCCIONES.md      consigna y escala

Después de recibir las respuestas:

    python -m tjepa.kit_validacion --puntuar validacion/respuestas.csv

    python -m tjepa.kit_validacion --top 25
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .hpipeline import gbm, prepare_all
from .pipeline import candidates, heur_feats, heuristics

CARPETA = "validacion"

INSTRUCCIONES = """# Validación experta de convergencias entre disciplinas

Gracias por participar. Vas a ver pares de disciplinas científicas (taxonomía de subcampos de
OpenAlex). Hoy esos pares **se citan o co-ocurren poco** entre sí. Un modelo estima que en los
próximos cinco años (hacia 2029) van a empezar a trabajar juntos con más frecuencia de lo que
se esperaría por azar.

Para cada par, completá la columna `puntaje` del archivo `pares_a_evaluar.csv`:

| Puntaje | Significado |
|---|---|
| 1 | Implausible: no veo razones para que converjan |
| 2 | Poco plausible |
| 3 | Plausible, pero no tengo señales concretas |
| 4 | Plausible: conozco señales (proyectos, financiamiento, publicaciones, problemas comunes) |
| 5 | Ya está ocurriendo o es muy probable |

Si no conocés lo suficiente alguna de las dos disciplinas, dejá el puntaje vacío y escribí `NS`
en `comentario`. En `comentario` podés anotar qué tema concreto los acercaría.

No sabés qué método propuso cada par, ni su puesto, a propósito: así la evaluación no se
contamina. Hay pares de varios métodos mezclados al azar.

Devolvé el archivo como `respuestas_<tu_nombre>.csv`, sin cambiar la columna `id`.
"""


def construir(top: int, data: str, ultimo: int, delta: int, seed: int | None = None):
    # el orden y los ids dependen de una semilla privada: con el código público no se puede
    # reconstruir qué método propuso cada par
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little")
    d = np.load(data, allow_pickle=True)
    years = list(d["years"])
    last = years.index(ultimo)
    W = d["W"][:last + 1]
    names = [str(x) for x in d["names"]]
    D = prepare_all(W, link="lift", min_count=20)
    E = D["E"]
    I, J, _ = candidates(E[last], E[last])
    H, _ = heuristics(E[last])
    clave = {(names[i], names[j]) for i, j in zip(I, J)}
    katz = H["Katz"][I, J]
    rng = np.random.default_rng(0)

    Xtr, ytr = [], []
    for tp in range(4, last - delta + 1):
        Ii, Jj, y = candidates(E[tp], E[tp + delta])
        Ht, _ = heuristics(E[tp])
        pos = np.where(y == 1)[0]
        neg = rng.choice(np.where(y == 0)[0], min(len(pos) * 20, int((y == 0).sum())), replace=False)
        idx = np.concatenate([pos, neg])
        Xtr.append(heur_feats(Ht, Ii[idx], Jj[idx]))
        ytr.append(y[idx])
    s_gbm = gbm(np.concatenate(Xtr), np.concatenate(ytr), heur_feats(H, I, J), 0)

    metodos = {"Katz": np.argsort(-katz)[:top], "Heurísticas (GBM)": np.argsort(-s_gbm)[:top]}
    filas = []
    for m, orden in metodos.items():
        for r, k in enumerate(orden, 1):
            filas.append((names[I[k]], names[J[k]], m, r))
    f = pd.read_csv("outputs/forecast_2029.csv")
    f = f[[(a, b) in clave or (b, a) in clave for a, b in zip(f.subcampo_a, f.subcampo_b)]]
    for r, x in enumerate(f.head(top).itertuples(), 1):
        filas.append((x.subcampo_a, x.subcampo_b, "H-JEPA + heurísticas", r))

    k = pd.DataFrame(filas, columns=["a", "b", "metodo", "puesto"])
    k["par"] = [" | ".join(sorted(p)) for p in zip(k.a, k.b)]
    pares = k.drop_duplicates("par")[["par"]].sample(frac=1, random_state=seed % 2**32).reset_index(drop=True)
    pares["id"] = [f"P{n:03d}" for n in range(1, len(pares) + 1)]
    k = k.merge(pares, on="par")
    os.makedirs(CARPETA, exist_ok=True)
    ab = pares.par.str.split(" \\| ", expand=True)
    pd.DataFrame({"id": pares.id, "disciplina_a": ab[0], "disciplina_b": ab[1], "puntaje": "", "comentario": ""}) \
        .to_csv(f"{CARPETA}/pares_a_evaluar.csv", index=False)
    k[["id", "par", "metodo", "puesto"]].sort_values(["metodo", "puesto"]).to_csv(f"{CARPETA}/clave_metodos.csv", index=False)
    open(f"{CARPETA}/INSTRUCCIONES.md", "w", encoding="utf-8").write(INSTRUCCIONES)
    import hashlib
    h = hashlib.sha256(open(f"{CARPETA}/clave_metodos.csv", "rb").read()).hexdigest()
    open(f"{CARPETA}/huella_clave.txt", "w").write(
        f"SHA-256 de clave_metodos.csv: {h}\nSe publica antes de la evaluación para poder verificar que la clave no se modificó después.\n")
    print(f"{len(pares)} pares únicos de {len(k)} propuestas ({top} por método) en {CARPETA}/")


def puntuar(archivos: list[str]):
    clave = pd.read_csv(f"{CARPETA}/clave_metodos.csv")
    r = pd.concat([pd.read_csv(a).assign(experto=os.path.basename(a)) for a in archivos])
    r["puntaje"] = pd.to_numeric(r["puntaje"], errors="coerce")
    m = clave.merge(r[["id", "experto", "puntaje"]], on="id").dropna(subset=["puntaje"])
    t = m.groupby("metodo").puntaje.agg(media="mean", n="count", plausibles=lambda s: (s >= 4).mean())
    print(t.round(2).to_string())
    return t


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--data", default="data/openalex_subfields.npz")
    p.add_argument("--ultimo", type=int, default=2024)
    p.add_argument("--delta", type=int, default=5)
    p.add_argument("--puntuar", nargs="*")
    a = p.parse_args()
    if a.puntuar:
        puntuar(a.puntuar)
    else:
        construir(a.top, a.data, a.ultimo, a.delta)
