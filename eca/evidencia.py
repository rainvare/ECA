"""Nivel de evidencia, suavizado bayesiano y benchmarks propios.

Toda cifra que devuelve la librería puede acompañarse de su fuente, su tamaño de muestra y un
nivel de evidencia en lenguaje natural, para que una persona o un agente sepa cuándo tomarla
como dato y cuándo como hipótesis.
"""
from __future__ import annotations

import pandas as pd

from . import datos

UMBRALES = ((200, "alta"), (50, "media"), (15, "baja"))
PRIOR_DEFECTO = 20


def nivel_evidencia(n: int | float | None, fuente: str, unidad: str = "casos") -> dict:
    """Clasifica un tamaño de muestra: alta (≥200), media (≥50), baja (≥15) o señal débil (<15)."""
    if n is None:
        return {"fuente": fuente, "n": None, "nivel": "sin dato", "texto": f"Sin dato en {fuente}."}
    n = int(n)
    nivel = next((nom for u, nom in UMBRALES if n >= u), "señal débil")
    if nivel == "señal débil":
        texto = f"Señal débil: {n} {unidad} en {fuente}. Tomarlo solo como hipótesis."
    else:
        texto = f"Evidencia {nivel}: {f'{n:,}'.replace(',', '.')} {unidad} ({fuente})."
    return {"fuente": fuente, "n": n, "nivel": nivel, "texto": texto}


def suavizar(k: float, n: float, base: float, prior: float = PRIOR_DEFECTO) -> float:
    """Proporción suavizada (bayes empírico): suma `prior` casos ficticios con la tasa `base`.
    Con prior=0 devuelve la proporción cruda."""
    return (k + prior * base) / (n + prior) if (n + prior) > 0 else base


def cruces(tipo: str = "aplicaciones", prior: float = PRIOR_DEFECTO, industria: str | None = None) -> pd.DataFrame:
    """Cruces industria × tipo de IA en GitHub con suavizado configurable.

    tipo: 'aplicaciones' (por títulos de PR) o 'librerias' (por librerías declaradas).
    Devuelve pct_crudo, pct (suavizado), lift (suavizado), n_repos_ia y nivel de evidencia.
    """
    c = datos.github_cruces(tipo).copy()
    col = "aplicacion" if tipo == "aplicaciones" else "familia_libreria"
    c["k"] = c.pct * c.n_repos_ia
    base = c.groupby(col).k.sum() / c.groupby(col).n_repos_ia.sum()
    c["base"] = c[col].map(base)
    c["pct_crudo"] = c.pct
    c["pct"] = [suavizar(k, n, b, prior) for k, n, b in zip(c.k, c.n_repos_ia, c.base)]
    c["lift"] = c.pct / c.base
    c["nivel"] = [nivel_evidencia(n, "AIDev", "repos con IA")["nivel"] for n in c.n_repos_ia]
    if industria:
        c = c[c.industria == datos.resolver_industria(industria)]
    return c[["industria", col, "pct", "pct_crudo", "lift", "n_repos_ia", "nivel"]].round(4).reset_index(drop=True)


def cargar_benchmark(ruta_o_df, columna_anio: str = "anio", columna_pct: str = "pct") -> pd.Series:
    """Carga un benchmark propio (CSV o DataFrame con año y % de adopción del sector de referencia),
    por ejemplo una encuesta local de América Latina o de una cámara sectorial. Devuelve una serie
    anual en % que `posicionar`, `diagnostico` y `pendiente_referencia` aceptan como `referencia`."""
    df = pd.read_csv(ruta_o_df) if isinstance(ruta_o_df, str) else ruta_o_df
    s = pd.Series(df[columna_pct].astype(float).to_numpy(), index=df[columna_anio].astype(int)).sort_index()
    return s * 100 if s.max() <= 1 else s


def pendiente_referencia(referencia: pd.Series, periodos_por_anio: int = 1) -> float | None:
    """Pendiente anual en logit de un benchmark propio, expresada por período (para `proyectar`)."""
    from .proyeccion import logit

    s = referencia.dropna()
    if len(s) < 2:
        return None
    a, b = s.index[0], s.index[-1]
    return float((logit(s.iloc[-1] / 100) - logit(s.iloc[0] / 100)) / (b - a) / periodos_por_anio)


def madurez_relativa(naces: list[str], pais: str = "EU27_2020", anio: int = 2025) -> float | None:
    """Cuántas veces más (o menos) IA usan las empresas del sector que el total de empresas del país.
    Sirve como proxy para organizaciones fuera de Europa: la posición relativa de un sector entre
    sectores viaja mejor entre países que el nivel absoluto."""
    eu = datos.empresas_eurostat()
    x = eu[(eu.pais == pais) & (eu.anio == anio)]
    tot = x[x.nace == "C10-S951_X_K"].pct_empresas_ia
    sec = x[x.nace.isin(naces)].pct_empresas_ia
    if tot.empty or sec.empty:
        return None
    return round(float(sec.mean() / tot.iloc[0]), 2)
