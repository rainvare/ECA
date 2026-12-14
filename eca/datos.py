"""Acceso a los datos de referencia incluidos en la librería (carpeta benchmarks/)."""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

import pandas as pd


def _ruta(nombre: str):
    return resources.files("eca").joinpath("benchmarks", nombre)


@lru_cache
def investigacion_subcampos() -> pd.DataFrame:
    """Penetración de IA en la investigación por subcampo de OpenAlex (% de trabajos): 2015, 2020, 2025 y proyección 2030."""
    with _ruta("investigacion_subcampos.csv").open() as f:
        return pd.read_csv(f)


@lru_cache
def investigacion_global() -> dict:
    with _ruta("investigacion_global.json").open() as f:
        return json.load(f)


@lru_cache
def empresas_eurostat() -> pd.DataFrame:
    """% de empresas (10+ empleados) que usan IA, por país, sector NACE y año (Eurostat isoc_eb_ain2)."""
    with _ruta("empresas_eurostat.csv").open() as f:
        return pd.read_csv(f)


@lru_cache
def github_industrias() -> pd.DataFrame:
    with _ruta("github_industrias.csv").open() as f:
        return pd.read_csv(f, index_col=0)


@lru_cache
def github_cruces(tipo: str = "aplicaciones") -> pd.DataFrame:
    """Cruces industria × tipo de aplicación ('aplicaciones') o × familia de librería ('librerias')."""
    with _ruta(f"github_cruces_{tipo}.csv").open() as f:
        return pd.read_csv(f)


@lru_cache
def convergencias_2029() -> pd.DataFrame:
    with _ruta("convergencias_2029.csv").open() as f:
        return pd.read_csv(f)


@lru_cache
def industrias() -> dict:
    with _ruta("industrias.json").open() as f:
        return json.load(f)


@lru_cache
def implementaciones() -> list[dict]:
    with _ruta("implementaciones.json").open() as f:
        return json.load(f)


def resolver_industria(nombre: str) -> str:
    """Devuelve el nombre canónico de una industria a partir de un texto aproximado."""
    nombres = list(industrias())
    n = nombre.strip().lower()
    for k in nombres:
        if k.lower() == n:
            return k
    for k in nombres:
        if n in k.lower() or k.lower().split(" ")[0] in n:
            return k
    raise ValueError(f"Industria desconocida: {nombre!r}. Opciones: {', '.join(nombres)}")
