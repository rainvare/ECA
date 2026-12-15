"""Benchmarks por industria y catálogo de implementaciones posibles con su evidencia."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import datos
from .evidencia import PRIOR_DEFECTO, cruces, madurez_relativa, nivel_evidencia
from .proyeccion import logit


def benchmark(industria: str, pais: str = "EU27_2020", prior: float = PRIOR_DEFECTO) -> dict:
    """Reúne la evidencia del proyecto para una industria: investigación, empresas y GitHub.

    prior: fuerza del suavizado bayesiano de los cruces de GitHub (0 = proporciones crudas).
    Cada bloque viene con su fuente, tamaño de muestra y nivel de evidencia en `evidencia`."""
    ind = datos.resolver_industria(industria)
    meta = datos.industrias()[ind]
    inv = datos.investigacion_subcampos()
    sub = inv[inv.subcampo.isin(meta["subcampos"])]
    investigacion = [
        {"subcampo": r.subcampo, "pct_2020": r.penetracion_2020, "pct_2025": r.penetracion_2025,
         "proyeccion_2030": r.proyeccion_2030, "rango_80_2030": [r.p10_2030, r.p90_2030]}
        for r in sub.itertuples()]
    eu = datos.empresas_eurostat()
    empresas = []
    for c in meta["nace"]:
        x = eu[(eu.pais == pais) & (eu.nace == c)].sort_values("anio")
        if len(x):
            serie = dict(zip(x.anio.astype(int), x.pct_empresas_ia))
            pend = None
            if {2021, 2025} <= set(serie):
                pend = round(float((logit(serie[2025] / 100) - logit(serie[2021] / 100)) / 4), 3)
            empresas.append({"nace": c, "sector": x.sector.iloc[0], "pais": pais,
                             "pct_empresas_ia": serie, "pendiente_logit_anual": pend})
    gi = datos.github_industrias()
    gh = gi.loc[ind].dropna().round(4).to_dict() if ind in gi.index else {}
    cr = cruces("aplicaciones", prior, ind)
    cr = cr[cr.lift >= 1.3].sort_values("lift", ascending=False)
    cl = cruces("librerias", prior, ind)
    cl = cl[cl.lift >= 1.3].sort_values("lift", ascending=False)
    n_t = int(datos.github_cruces("aplicaciones").query("industria == @ind").n_repos_ia.max() or 0)
    n_l = int(datos.github_cruces("librerias").query("industria == @ind").n_repos_ia.max() or 0)
    conv = datos.convergencias_2029()
    conv = conv[conv.subcampo_a.isin(meta["subcampos"]) | conv.subcampo_b.isin(meta["subcampos"])].head(5)
    return {
        "industria": ind,
        "investigacion": investigacion,
        "empresas": empresas,
        "github": gh,
        "aplicaciones_distintivas": cr[["aplicacion", "pct", "pct_crudo", "lift"]].to_dict(orient="records"),
        "librerias_distintivas": cl[["familia_libreria", "pct", "pct_crudo", "lift"]].to_dict(orient="records"),
        "convergencias_2029": conv[["subcampo_a", "subcampo_b", "prob", "puentes"]].to_dict(orient="records"),
        "evidencia": {
            "investigacion": {"fuente": "OpenAlex", "nivel": "media",
                              "texto": "Curva S validada: error mediano 27% (2020→2025); no superó a la persistencia en 2015→2020."},
            "empresas": {"fuente": f"Eurostat ({pais})", "nivel": "alta" if empresas else "sin dato",
                         "madurez_relativa": madurez_relativa(meta["nace"], pais) if meta["nace"] else None},
            "github_aplicaciones": nivel_evidencia(n_t, "AIDev, títulos de PR", "repositorios con IA"),
            "github_librerias": nivel_evidencia(n_l, "AIDev, librerías declaradas", "repositorios con IA"),
            "suavizado_prior": prior,
        },
        "implementaciones": [i for i in datos.implementaciones() if i["industria"] == ind],
        "nota": ("La investigación anticipa poco la adopción empresarial (no validado); GitHub refleja lo que "
                 "construyen desarrolladores con agentes de código. Ver RESULTADOS_*.md del proyecto."),
    }


def oportunidades(descripcion: str | None = None, industria: str | None = None, cliente=None,
                  top: int = 5, etapas: tuple = ("madura", "oportunidad", "temprana")) -> list[dict]:
    """Ordena el catálogo de implementaciones para una organización.

    - Con `industria`: filtra por esa industria.
    - Con `descripcion` (texto libre sobre la organización o sus procesos): ordena por similitud.
      Usa embeddings de la API de la organización si `cliente` tiene modelo de embeddings; si no, TF-IDF.
    """
    cat = [i for i in datos.implementaciones() if i["etapa"] in etapas]
    if industria:
        ind = datos.resolver_industria(industria)
        propias = [i for i in cat if i["industria"] == ind]
        cat = propias + [i for i in cat if i["industria"] != ind]
    if not descripcion:
        orden = {"oportunidad": 0, "madura": 1, "temprana": 2}
        res = sorted(cat, key=lambda i: (i["industria"] != (ind if industria else None), orden[i["etapa"]]))
        return [dict(i, similitud=None) for i in res[:top]]
    docs = [f"{i['industria']}. {i['implementacion']}. {' '.join(i['componentes'])}" for i in cat]
    sims = _similitud(descripcion, docs, cliente)
    if industria:
        sims = sims + np.array([0.15 if i["industria"] == ind else 0.0 for i in cat])
    orden = np.argsort(-sims)[:top]
    return [dict(cat[j], similitud=round(float(sims[j]), 3)) for j in orden]


def _similitud(consulta: str, docs: list[str], cliente=None) -> np.ndarray:
    if cliente is not None and getattr(cliente, "modelo_embeddings", None):
        v = np.array(cliente.embeddings([consulta] + docs), dtype=float)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v[1:] @ v[0]
    from sklearn.feature_extraction.text import TfidfVectorizer

    m = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True).fit(docs + [consulta])
    X = m.transform(docs + [consulta])
    return (X[:-1] @ X[-1].T).toarray().ravel()


def posicionar(pct_organizacion: float, industria: str, pais: str = "EU27_2020", referencia=None) -> dict:
    """Compara el % de adopción de una organización (equipos, procesos o empleados que usan IA) con las
    empresas de su sector en Eurostat 2025. Es una referencia gruesa: Eurostat mide empresas que usan
    al menos una tecnología de IA, no la intensidad de uso.

    referencia: benchmark propio (un % o una serie de `cargar_benchmark`) en lugar de Eurostat."""
    if referencia is not None:
        p = pct_organizacion / 100 if pct_organizacion > 1 else pct_organizacion
        ref = float(referencia.iloc[-1]) if hasattr(referencia, "iloc") else float(referencia)
        return {"industria": datos.resolver_industria(industria), "pct_organizacion": round(p * 100, 1),
                "comparacion": [{"sector": "benchmark propio", "pct_sector": ref, "diferencia_pp": round(p * 100 - ref, 1)}]}
    b = benchmark(industria, pais)
    p = pct_organizacion / 100 if pct_organizacion > 1 else pct_organizacion
    comps = []
    for e in b["empresas"]:
        ref = e["pct_empresas_ia"].get(2025)
        if ref is not None:
            comps.append({"sector": e["sector"], "pct_sector_2025": ref,
                          "diferencia_pp": round(p * 100 - ref, 1)})
    return {"industria": b["industria"], "pct_organizacion": round(p * 100, 1), "comparacion": comps}


def tabla_industrias() -> pd.DataFrame:
    """Resumen de todas las industrias: IA en GitHub (títulos y librerías) y cantidad de implementaciones."""
    gi = datos.github_industrias()[["tasa_ia_titulos", "tasa_ia_librerias", "repos_clasificados"]]
    cat = pd.Series([i["industria"] for i in datos.implementaciones()]).value_counts().rename("implementaciones")
    return gi.join(cat).fillna({"implementaciones": 0})
