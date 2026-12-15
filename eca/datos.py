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


ALIAS = {
    "contab": "Finanzas y seguros", "banc": "Finanzas y seguros", "seguro": "Finanzas y seguros", "fintech": "Finanzas y seguros",
    "abogad": "Legal", "jurid": "Legal", "juríd": "Legal", "notar": "Legal",
    "hospital": "Salud", "clínic": "Salud", "clinic": "Salud", "farmac": "Salud", "médic": "Salud",
    "escuela": "Educación", "universidad": "Educación", "educa": "Educación",
    "tienda": "Comercio y retail", "retail": "Comercio y retail", "ecommerce": "Comercio y retail", "comercio": "Comercio y retail",
    "construc": "Inmobiliario y construcción", "inmobil": "Inmobiliario y construcción",
    "logíst": "Logística y transporte", "logist": "Logística y transporte", "transporte": "Logística y transporte",
    "energ": "Energía y clima", "agro": "Agro y alimentos", "aliment": "Agro y alimentos", "fábrica": "Industria y manufactura",
    "manufact": "Industria y manufactura", "industria": "Industria y manufactura", "juego": "Videojuegos",
    "medio": "Medios y entretenimiento", "periodis": "Medios y entretenimiento", "marketing": "Marketing y ventas",
    "ventas": "Marketing y ventas", "recursos humanos": "Empleo y RR. HH.", "rrhh": "Empleo y RR. HH.",
    "gobierno": "Gobierno y sector público", "municip": "Gobierno y sector público", "público": "Gobierno y sector público",
    "turismo": "Turismo y viajes", "hotel": "Turismo y viajes", "deporte": "Deporte y bienestar", "investigación": "Ciencia e investigación",
}


def resolver_industria(nombre: str) -> str:
    """Devuelve el nombre canónico de una industria a partir de un texto aproximado
    (acepta sinónimos comunes, como 'contabilidad' o 'estudio jurídico')."""
    nombres = list(industrias())
    n = nombre.strip().lower()
    for k in nombres:
        if k.lower() == n:
            return k
    for k in nombres:
        if n in k.lower() or k.lower().split(" ")[0] in n:
            return k
    for a, k in ALIAS.items():
        if a in n:
            return k
    raise ValueError(f"Industria desconocida: {nombre!r}. Opciones: {', '.join(nombres)}")
