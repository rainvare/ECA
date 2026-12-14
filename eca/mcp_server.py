"""Servidor MCP de ECA: expone la librería como herramientas para el asistente de IA de la organización.

Así el asistente puede combinar estas herramientas con los datos internos a los que ya accede
(por ejemplo, otros servidores MCP con planillas, tickets o repositorios de la organización).

Uso (stdio):
    eca mcp
o en la configuración del cliente MCP:
    {"mcpServers": {"eca": {"command": "eca", "args": ["mcp"]}}}

Si se definen ECA_LLM_MODEL (y ECA_LLM_BASE_URL / ECA_LLM_API_KEY / ECA_EMBED_MODEL), la herramienta
de clasificación y la de oportunidades pueden usar la API de IA de la organización.
"""
from __future__ import annotations

import pandas as pd

try:  # SDK de MCP 2.x
    from mcp.server.mcpserver import MCPServer as _Servidor
except ImportError:  # SDK de MCP 1.x
    from mcp.server.fastmcp import FastMCP as _Servidor

from . import datos
from .clasificar import clasificar
from .llm import cliente_desde_entorno
from .oportunidades import benchmark, oportunidades, posicionar
from .proyeccion import pendiente_sector, proyectar

mcp = _Servidor("eca")


@mcp.tool()
def eca_proyectar_adopcion(periodos: list[str], valores: list[float], horizonte: int = 12,
                           frecuencia: str = "M", industria_referencia: str | None = None) -> dict:
    """Proyecta la adopción de IA de la organización (proporción 0–1 o % 0–100 por período: equipos,
    procesos o empleados que usan IA). Elige el método por backtest sobre la propia serie y da un rango
    del 80%. Con series cortas usa la pendiente del sector de referencia en Eurostat si se indica
    `industria_referencia`. frecuencia: 'M' mensual, 'Q' trimestral, 'A' anual."""
    s = pd.Series(valores, index=pd.to_datetime(periodos) if frecuencia else periodos)
    pref = None
    if industria_referencia:
        naces = datos.industrias()[datos.resolver_industria(industria_referencia)]["nace"]
        if naces:
            pref = pendiente_sector(naces, periodos_por_anio={"M": 12, "Q": 4, "A": 1}[frecuencia])
    return proyectar(s, horizonte, pendiente_ref=pref, frecuencia=frecuencia).a_dict()


@mcp.tool()
def eca_benchmark_industria(industria: str, pais: str = "EU27_2020") -> dict:
    """Evidencia del proyecto ECA para una industria: IA en la investigación (2020/2025/proyección 2030),
    % de empresas que usan IA (Eurostat, por país; códigos de 2 letras como ES, DE o EU27_2020), qué se
    construye en GitHub y las implementaciones posibles del catálogo."""
    return benchmark(industria, pais)


@mcp.tool()
def eca_oportunidades(descripcion: str | None = None, industria: str | None = None, top: int = 5) -> list[dict]:
    """Implementaciones de IA posibles para una organización, con su etapa (madura, oportunidad,
    temprana) y evidencia. `descripcion`: texto libre sobre la organización o sus procesos."""
    return oportunidades(descripcion, industria, cliente_desde_entorno(), top)


@mcp.tool()
def eca_clasificar_textos(textos: list[str], usar_api_ia: bool = False) -> list[dict]:
    """Clasifica textos (proyectos, procesos, tickets) por industria, si incorporan IA en el producto y
    tipo de aplicación. Por defecto con palabras clave; con `usar_api_ia` usa el modelo configurado."""
    return clasificar(textos, cliente_desde_entorno() if usar_api_ia else None)


@mcp.tool()
def eca_posicionar_organizacion(pct_adopcion: float, industria: str, pais: str = "EU27_2020") -> dict:
    """Compara el % de adopción de IA de la organización con las empresas de su sector (Eurostat 2025)."""
    return posicionar(pct_adopcion, industria, pais)


@mcp.tool()
def eca_industrias() -> list[str]:
    """Lista de industrias reconocidas por ECA."""
    return list(datos.industrias())


@mcp.tool()
def eca_metodologia() -> str:
    """Qué mide ECA, qué está validado y qué no."""
    return METODOLOGIA


METODOLOGIA = """ECA (En Cinco Años) — evidencia y límites
- Investigación: % de trabajos científicos con IA por disciplina (OpenAlex 1995–2025). Proyección 2030 por
  curva S validada con backtests 2015→2020 y 2020→2025 (error relativo mediano 27–40%). Global: 2,7% (2025) → ~5% (2030).
- Empresas: Eurostat 2021–2025 por país y sector. La investigación NO anticipó la adopción empresarial (prueba negativa).
- GitHub: 7,7 M de PRs de agentes de código; industria por palabras clave (~84% de precisión) y librerías declaradas.
  ~1 de cada 5 proyectos pone IA en el producto; la proporción es estable (sin tendencia validable).
- Proyección de una organización: se elige el método por backtest sobre su propia serie; con series cortas se usa la
  pendiente del sector en Eurostat. Los rangos del 80% salen de errores observados.
- Las 'oportunidades' son hipótesis con evidencia, no predicciones validadas."""


def main():
    mcp.run()


if __name__ == "__main__":
    main()
