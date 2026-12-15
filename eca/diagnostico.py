"""Diagnóstico ejecutivo: una síntesis legible por una persona o por el asistente de IA de la dirección.

Responde cuatro preguntas con la evidencia del proyecto y marca cuánto se puede confiar en cada dato:
qué hace el sector hoy, dónde está la organización, qué espacios quedan vacíos y qué preguntarle al
equipo técnico. No usa ningún modelo de lenguaje: el cálculo es determinístico y auditable.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from . import datos
from .evidencia import PRIOR_DEFECTO, cruces, madurez_relativa, nivel_evidencia
from .oportunidades import oportunidades


@dataclass
class Diagnostico:
    industria: str
    resumen: str
    sector_hoy: dict
    posicion: dict | None
    que_se_construye: list
    espacios_vacios: list
    investigacion: list
    convergencias: list
    evidencia: list
    siguientes_pasos: list
    advertencias: list = field(default_factory=list)

    def a_dict(self) -> dict:
        return asdict(self)

    def a_markdown(self) -> str:
        L = [f"## Diagnóstico de IA · {self.industria}", "", self.resumen, ""]
        if self.espacios_vacios:
            L += ["**Dónde hay espacio**", ""] + [f"- {e['implementacion']} ({e['etapa']}{'' if e['industria'] == self.industria else ', ' + e['industria']}): {e['por_que']}" for e in self.espacios_vacios] + [""]
        L += ["**Qué tan sólida es la evidencia**", ""] + [f"- {e['texto']}" for e in self.evidencia] + [""]
        L += ["**Preguntas para el equipo**", ""] + [f"- {p}" for p in self.siguientes_pasos]
        if self.advertencias:
            L += ["", "*" + " ".join(self.advertencias) + "*"]
        return "\n".join(L)


def _min(t):
    return t[:1].lower() + t[1:]


def _pct(x):
    return f"{x:.0f}%" if x >= 10 else f"{x:.1f}%".replace(".", ",")


def diagnostico(industria: str, pct_adopcion: float | None = None, procesos: str | None = None,
                pais: str = "EU27_2020", referencia: pd.Series | float | None = None,
                prior: float = PRIOR_DEFECTO, cliente=None, top: int = 3) -> Diagnostico:
    """Diagnóstico ejecutivo de una organización.

    industria     nombre aproximado (ver `datos.industrias()`).
    pct_adopcion  % de equipos, procesos o personas que ya usan IA (opcional).
    procesos      texto libre con los procesos principales (opcional): ordena las oportunidades.
    pais          país de Eurostat para comparar (código de 2 letras o EU27_2020).
    referencia    benchmark propio (% o serie anual de `cargar_benchmark`); reemplaza a Eurostat.
    prior         fuerza del suavizado para industrias con pocos repositorios.
    cliente       ClienteIA opcional: solo se usa para embeddings al ordenar oportunidades.
    """
    ind = datos.resolver_industria(industria)
    meta = datos.industrias()[ind]
    adv, evid = [], []

    # 1. qué hace el sector hoy
    if referencia is not None:
        ref = float(referencia.iloc[-1]) if isinstance(referencia, pd.Series) else float(referencia)
        anio = int(referencia.index[-1]) if isinstance(referencia, pd.Series) else None
        sector = {"pct_empresas_ia": ref, "anio": anio, "fuente": "el benchmark propio", "madurez_relativa": None}
        evid.append({"fuente": "benchmark propio", "n": None, "nivel": "a cargo de quien lo aporta",
                     "texto": "Referencia del sector aportada por la organización."})
    else:
        eu = datos.empresas_eurostat()
        x = eu[(eu.pais == pais) & (eu.nace.isin(meta["nace"]))]
        if x.empty:
            sector = {"pct_empresas_ia": None, "anio": None, "fuente": "Eurostat", "madurez_relativa": None}
            adv.append(f"Eurostat no tiene un sector equivalente a {ind} en {pais}.")
        else:
            u = x.anio.max()
            serie = x.groupby("anio").pct_empresas_ia.mean()
            sector = {"pct_empresas_ia": round(float(serie[u]), 1), "anio": int(u),
                      "pct_hace_dos_anios": round(float(serie.get(u - 2, float("nan"))), 1) if (u - 2) in serie else None,
                      "fuente": f"Eurostat ({pais})", "madurez_relativa": madurez_relativa(meta["nace"], pais)}
            evid.append({"fuente": "Eurostat", "n": None, "nivel": "alta",
                         "texto": "Evidencia alta: encuesta oficial a empresas de 10 o más empleados (Eurostat). Mide uso declarado, no intensidad."})
        adv.append("Eurostat describe empresas europeas. Fuera de Europa conviene leer la madurez relativa del "
                       "sector (cuántas veces más IA usa que el promedio) o cargar un benchmark local.")

    # 2. posición de la organización
    posicion = None
    ref = sector.get("pct_empresas_ia")
    if pct_adopcion is not None and ref is not None:
        p = pct_adopcion * 100 if pct_adopcion <= 1 else pct_adopcion
        posicion = {"pct_organizacion": round(p, 1), "pct_sector": ref, "diferencia_pp": round(p - ref, 1),
                    "lectura": ("por encima" if p > ref + 2 else "por debajo" if p < ref - 2 else "en línea con") + " del sector"}
        adv.append("El % de la organización y el de Eurostat no miden exactamente lo mismo: Eurostat cuenta empresas "
                   "que usan al menos una tecnología de IA.")

    # 3. qué se construye en GitHub (suavizado)
    cr = cruces("aplicaciones", prior, ind).sort_values("lift", ascending=False)
    n_ia = int(cr.n_repos_ia.iloc[0]) if len(cr) else 0
    ev_gh = nivel_evidencia(n_ia, "AIDev, GitHub", "repositorios con IA")
    evid.append(ev_gh)
    que = [{"aplicacion": r.aplicacion, "pct": round(r.pct * 100, 1), "veces_el_promedio": round(r.lift, 2)}
           for r in cr.head(top).itertuples() if r.lift >= 1.1]

    # 4. espacios vacíos: oportunidades del catálogo
    ops = oportunidades(procesos, ind, cliente, top=top * 2, etapas=("oportunidad", "madura", "temprana"))
    esp = []
    for o in ops:
        if o["industria"] != ind and len(esp) >= top:
            break
        esp.append({"implementacion": o["implementacion"], "etapa": o["etapa"], "industria": o["industria"],
                    "por_que": o["evidencia"], "componentes": o["componentes"]})
    esp = esp[:top]

    # 5. investigación y convergencias
    inv = datos.investigacion_subcampos()
    sub = inv[inv.subcampo.isin(meta["subcampos"])].sort_values("proyeccion_2030", ascending=False)
    invest = [{"disciplina": r.subcampo, "pct_2025": round(r.penetracion_2025, 2), "pct_2030": round(r.proyeccion_2030, 2),
               "rango_80_2030": [round(r.p10_2030, 2), round(r.p90_2030, 2)]} for r in sub.head(top).itertuples()]
    evid.append({"fuente": "OpenAlex", "n": None, "nivel": "media",
                 "texto": "Evidencia media: la proyección científica erró 27% (mediana) de 2020 a 2025 y no le ganó a la persistencia de 2015 a 2020. Además, la investigación no anticipó la adopción empresarial."})
    conv = datos.convergencias_2029()
    conv = conv[conv.subcampo_a.isin(meta["subcampos"]) | conv.subcampo_b.isin(meta["subcampos"])].head(2)
    convs = [{"par": f"{r.subcampo_a} ↔ {r.subcampo_b}", "puesto": int(r.rank),
              "puentes": r.puentes.split("; ") if isinstance(r.puentes, str) else []} for r in conv.itertuples()]

    # 6. resumen y preguntas
    partes = []
    if ref is not None:
        s = f"En {sector['fuente']}, el {_pct(ref)} de las empresas del sector usa IA"
        if sector.get("pct_hace_dos_anios"):
            s += f" (era {_pct(sector['pct_hace_dos_anios'])} dos años antes)"
        if sector.get("madurez_relativa"):
            s += f", {sector['madurez_relativa']:.1f} veces el promedio de todas las empresas".replace(".", ",", 1)
        partes.append(s + ".")
    if ref is None:
        partes.append(f"Eurostat no tiene un sector equivalente a {ind}: para comparar la organización hace falta un benchmark propio.")
    if posicion:
        partes.append(f"La organización está {posicion['lectura']} ({_pct(posicion['pct_organizacion'])}).")
    if que:
        partes.append("En código abierto, este sector construye sobre todo " +
                      ", ".join(_min(q["aplicacion"]) for q in que) + ".")
    opp = [e for e in esp if e["etapa"] == "oportunidad"]
    if opp:
        partes.append(f"Espacio con poca oferta: {_min(opp[0]['implementacion'].split(';')[0])}.")
    if ev_gh["nivel"] in ("baja", "señal débil"):
        partes.append(f"Ojo: hay pocos proyectos de este sector en GitHub ({n_ia}); esa parte es una hipótesis.")

    pasos = []
    if posicion and posicion["diferencia_pp"] < -2:
        pasos.append("¿Qué procesos ya usan IA en empresas comparables y todavía no en la nuestra, y qué nos frena: datos, personas o proveedores?")
    elif posicion:
        pasos.append("¿Cómo estamos midiendo el impacto de lo que ya usamos, más allá de la cantidad de equipos que lo usan?")
    else:
        pasos.append("¿Qué porcentaje de nuestros equipos o procesos usa IA hoy, y cómo lo medimos todos los meses?")
    if esp:
        pasos.append(f"¿Tenemos los datos propios que necesitaría «{esp[0]['implementacion'].split(';')[0]}» y quién sería responsable de probarlo en 90 días?")
    pasos.append("¿Construimos, compramos o adaptamos? En este sector, ¿qué parte ya resuelven proveedores?")

    return Diagnostico(ind, " ".join(partes), sector, posicion, que, esp, invest, convs, evid, pasos, adv)
