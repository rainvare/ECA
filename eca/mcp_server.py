"""Servidor MCP de ECA: la evidencia del proyecto como herramientas para el asistente de IA de la organización.

Pensado para que lo use quien decide, a través de su asistente: cada herramienta devuelve una
`sintesis` en lenguaje natural, la `evidencia` (fuente, tamaño de muestra y nivel de confianza) y
los `datos` estructurados para quien quiera auditarlos. El asistente debe transmitir el nivel de
evidencia: si dice "señal débil", el dato es una hipótesis.

Local (stdio), para el asistente de una persona:
    eca mcp
    {"mcpServers": {"eca": {"command": "eca", "args": ["mcp"]}}}

Remoto (HTTP), para que el equipo de TI lo conecte al asistente corporativo:
    eca mcp --http --host 0.0.0.0 --port 8000      # endpoint: http://servidor:8000/mcp
    docker build -t eca . && docker run -p 8000:8000 eca

Si se definen ECA_LLM_MODEL (y ECA_LLM_BASE_URL / ECA_LLM_API_KEY / ECA_EMBED_MODEL), la herramienta
de clasificación y el orden de oportunidades pueden usar la API de IA de la organización.
"""
from __future__ import annotations

import pandas as pd

try:  # SDK de MCP 2.x
    from mcp.server.mcpserver import MCPServer as _Servidor
except ImportError:  # SDK de MCP 1.x
    from mcp.server.fastmcp import FastMCP as _Servidor

from . import datos
from .clasificar import clasificar
from .diagnostico import diagnostico
from .evidencia import PRIOR_DEFECTO, nivel_evidencia
from .llm import cliente_desde_entorno
from .oportunidades import benchmark, oportunidades, posicionar
from .proyeccion import pendiente_sector, proyectar

INSTRUCCIONES = (
    "ECA aporta evidencia empírica sobre la adopción de IA por industria: investigación científica (OpenAlex), "
    "empresas europeas (Eurostat) y lo que se construye en GitHub. Empezá por eca_diagnostico para preguntas "
    "de dirección. Citá siempre el nivel de evidencia de cada dato; con 'señal débil' presentalo como hipótesis. "
    "Eurostat describe Europa: para otros países usá la madurez relativa del sector o un benchmark local.")

mcp = _Servidor("eca", instructions=INSTRUCCIONES)


def _pct(x):
    return f"{x * 100:.0f}%" if x >= 0.1 else f"{x * 100:.1f}%".replace(".", ",")


@mcp.tool()
def eca_diagnostico(industria: str, pct_adopcion: float | None = None, procesos: str | None = None,
                    pais: str = "EU27_2020", pct_referencia_propia: float | None = None) -> dict:
    """Diagnóstico ejecutivo de IA para una organización: qué hace su sector hoy, dónde está ella, qué
    espacios quedan vacíos y qué preguntarle al equipo técnico, con el nivel de evidencia de cada dato.
    `industria`: texto aproximado (p. ej. 'estudio jurídico', 'clínica', 'retail').
    `pct_adopcion`: % de equipos, procesos o personas que ya usan IA (opcional).
    `procesos`: descripción libre de los procesos principales (opcional).
    `pais`: código Eurostat (ES, DE, FR... o EU27_2020).
    `pct_referencia_propia`: % de adopción del sector según una fuente local, si la organización la tiene."""
    d = diagnostico(industria, pct_adopcion, procesos, pais, pct_referencia_propia, cliente=cliente_desde_entorno())
    return {"sintesis": d.resumen, "espacios_vacios": d.espacios_vacios, "preguntas_para_el_equipo": d.siguientes_pasos,
            "evidencia": d.evidencia, "advertencias": d.advertencias,
            "datos": {"sector": d.sector_hoy, "posicion": d.posicion, "que_se_construye": d.que_se_construye,
                      "investigacion": d.investigacion, "convergencias": d.convergencias},
            "informe_markdown": d.a_markdown()}


@mcp.tool()
def eca_benchmark_industria(industria: str, pais: str = "EU27_2020", suavizado: float = PRIOR_DEFECTO) -> dict:
    """Evidencia de una industria: IA en la investigación (2025 y proyección 2030), % de empresas con IA
    (Eurostat, por país) y qué tipos de IA se construyen en GitHub, con suavizado bayesiano para industrias
    con pocos proyectos (`suavizado`: repos ficticios con la tasa global; 0 = sin suavizar)."""
    b = benchmark(industria, pais, suavizado)
    ev = b["evidencia"]
    partes = []
    for e in b["empresas"][:3]:
        v = e["pct_empresas_ia"].get(2025)
        if v is not None:
            partes.append(f"{e['sector']}: {v:.0f}% de las empresas usa IA (2025)")
    mr = ev["empresas"].get("madurez_relativa")
    if mr:
        partes.append(f"el sector usa {mr:.1f} veces más IA que el promedio de las empresas".replace(".", ","))
    gh = b["github"]
    if gh.get("tasa_ia_librerias") is not None:
        partes.append(f"{_pct(gh['tasa_ia_librerias'])} de sus proyectos en GitHub pone IA en el producto")
    if b["aplicaciones_distintivas"]:
        partes.append("lo distintivo: " + ", ".join(a["aplicacion"] for a in b["aplicaciones_distintivas"][:3]))
    s = f"{b['industria']}: " + "; ".join(partes) + "." if partes else f"{b['industria']}: sin datos suficientes."
    return {"sintesis": s, "evidencia": [ev["empresas"], ev["github_aplicaciones"], ev["github_librerias"], ev["investigacion"]],
            "datos": b}


@mcp.tool()
def eca_oportunidades(descripcion: str | None = None, industria: str | None = None, top: int = 5) -> dict:
    """Implementaciones de IA posibles para una organización, con su etapa (madura: se puede hacer hoy;
    oportunidad: demanda creciente y poca oferta abierta; temprana: poca evidencia) y por qué.
    `descripcion`: texto libre sobre la organización o sus procesos."""
    ops = oportunidades(descripcion, industria, cliente_desde_entorno(), top)
    cr = datos.github_cruces("aplicaciones")
    for o in ops:
        n = cr[cr.industria == o["industria"]].n_repos_ia.max()
        o["evidencia_github"] = nivel_evidencia(None if pd.isna(n) else n, "AIDev", "repositorios con IA")
    hay = [o for o in ops if o["etapa"] == "oportunidad"]
    s = (f"{len(ops)} implementaciones; {len(hay)} son espacios con poca oferta" +
         (f", la principal: {hay[0]['implementacion']}." if hay else "."))
    return {"sintesis": s, "oportunidades": ops,
            "advertencia": "Son hipótesis con evidencia, no predicciones validadas."}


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
    p = proyectar(s, horizonte, pendiente_ref=pref, frecuencia=frecuencia)
    u = p.tabla.iloc[-1]
    nombres = {"persistencia": "persistencia", "tendencia": "curva S", "amortiguada": "curva S amortiguada", "sector": "pendiente del sector"}
    conf = "alta" if p.n_errores_backtest >= 30 else "media" if p.n_errores_backtest >= 8 else "baja"
    return {"sintesis": (f"Dentro de {horizonte} períodos: {u.p * 100:.0f}% (rango 80%: {u.p10 * 100:.0f}–{u.p90 * 100:.0f}%), "
                         f"con el método {nombres.get(p.metodo, p.metodo)}, elegido porque fue el que mejor habría acertado en el pasado de esta serie."),
            "evidencia": [{"fuente": "serie de la organización", "n": len(s), "nivel": conf,
                           "texto": f"Confianza {conf}: {p.n_errores_backtest} errores de backtest para calibrar el rango."}],
            "advertencias": p.advertencias, "datos": p.a_dict()}


@mcp.tool()
def eca_posicionar_organizacion(pct_adopcion: float, industria: str, pais: str = "EU27_2020") -> dict:
    """Compara el % de adopción de IA de la organización con las empresas de su sector (Eurostat 2025)."""
    r = posicionar(pct_adopcion, industria, pais)
    if not r["comparacion"]:
        return {"sintesis": "Eurostat no tiene un sector equivalente para comparar.", "datos": r}
    c = r["comparacion"][0]
    return {"sintesis": f"La organización ({r['pct_organizacion']:.0f}%) está {abs(c['diferencia_pp']):.0f} puntos "
                        f"{'por encima' if c['diferencia_pp'] >= 0 else 'por debajo'} de {c['sector']} ({c['pct_sector_2025']:.0f}%).",
            "advertencia": "Eurostat cuenta empresas que usan al menos una tecnología de IA: no mide intensidad de uso.",
            "datos": r}


@mcp.tool()
def eca_clasificar_textos(textos: list[str], usar_api_ia: bool = False) -> list[dict]:
    """Clasifica textos (proyectos, procesos, tickets) por industria, si incorporan IA en el producto y
    tipo de aplicación. Por defecto con palabras clave (~84% de precisión); con `usar_api_ia` usa el modelo configurado."""
    return clasificar(textos, cliente_desde_entorno() if usar_api_ia else None)


@mcp.tool()
def eca_industrias() -> list[str]:
    """Lista de industrias reconocidas por ECA (acepta también sinónimos como 'contabilidad' o 'clínica')."""
    return list(datos.industrias())


@mcp.tool()
def eca_metodologia() -> str:
    """Qué mide ECA, qué está validado y qué no."""
    return METODOLOGIA


METODOLOGIA = """ECA (En Cinco Años): evidencia y límites
- Investigación: % de trabajos científicos con IA por disciplina (OpenAlex 1995–2025). Global: 2,6% (2025) → ~5% (2030),
  rango 80% de 3% a 12%. La curva S erró 27% (mediana) de 2020 a 2025, pero no superó a la persistencia de 2015 a 2020.
- Empresas: Eurostat 2021–2025 por país y sector (8% → 20% en la UE entre 2023 y 2025). La investigación NO anticipó la
  adopción empresarial (prueba negativa). Fuera de Europa, usar la madurez relativa del sector o un benchmark local.
- GitHub: 7,7 M de PRs de agentes de código (solo repos públicos que ya usan agentes). Industria por palabras clave
  (~84% de precisión). ~1 de cada 5 proyectos pone IA en el producto; proporción estable en 11 meses.
- Niveles de evidencia por tamaño de muestra: alta ≥200, media ≥50, baja ≥15, señal débil <15 (tomar como hipótesis).
- Convergencias entre disciplinas: H-JEPA + heurísticas mejora a las heurísticas solas en 4 de 4 cortes temporales
  (+0,02 de AUC); los puntajes ordenan pero no son probabilidades.
- Las 'oportunidades' son hipótesis con evidencia, no predicciones validadas."""


def main(http: bool = False, host: str = "127.0.0.1", port: int = 8000):
    if not http:
        mcp.run()
        return
    try:
        mcp.run(transport="streamable-http", host=host, port=port)
    except TypeError:  # SDK 1.x: host y puerto van en la configuración
        mcp.settings.host, mcp.settings.port = host, port
        mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
