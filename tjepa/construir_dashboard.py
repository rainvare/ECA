"""Arma docs/index.html: inyecta los resultados del proyecto en docs/_plantilla.html."""
import json
import math

import numpy as np
import pandas as pd

from eca import datos
from eca.proyeccion import pendiente_sector


def r(x, n=2):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def il(x):
    return 1 / (1 + np.exp(-x))


def pend(L, t, k=5):
    x = np.arange(k) - (k - 1) / 2
    seg = L[t - k + 1:t + 1]
    return (x[:, None] * (seg - seg.mean(0))).sum(0) / (x ** 2).sum()


PAISES = {"EU27_2020": "Unión Europea (27)", "DK": "Dinamarca", "FI": "Finlandia", "SE": "Suecia", "BE": "Bélgica",
          "LU": "Luxemburgo", "NL": "Países Bajos", "MT": "Malta", "IE": "Irlanda", "AT": "Austria", "DE": "Alemania",
          "SI": "Eslovenia", "NO": "Noruega", "FR": "Francia", "CZ": "Chequia", "ES": "España", "EE": "Estonia",
          "LT": "Lituania", "HR": "Croacia", "PT": "Portugal", "SK": "Eslovaquia", "IT": "Italia", "CY": "Chipre",
          "LV": "Letonia", "EL": "Grecia", "HU": "Hungría", "BG": "Bulgaria", "PL": "Polonia", "RO": "Rumania",
          "TR": "Turquía", "RS": "Serbia", "MK": "Macedonia del Norte", "BA": "Bosnia y Herzegovina", "ME": "Montenegro",
          "AL": "Albania", "IS": "Islandia"}

ARQ = [
    {"c": "Grafo de la ciencia por año", "t": "Grafo de co-ocurrencias por año",
     "d": "252 subcampos de OpenAlex. Para cada año, cuántos trabajos comparten cada par de disciplinas. Dos disciplinas están <b>conectadas</b> si en los últimos 5 años co-ocurren más de lo esperable por azar (lift ≥ 1)."},
    {"c": "Encoder GCN de contexto", "t": "Encoder de contexto (GCN) con enmascarado",
     "d": "Una red neuronal sobre grafos lee la vecindad de cada disciplina. Se ocultan al azar el 20% de las conexiones (como en I-JEPA) para que aprenda estructura y no memorice. Usa rasgos estructurales, no identidades."},
    {"c": "Grupos sin etiquetas", "t": "Nivel 2: grupos de disciplinas",
     "d": "Las disciplinas se agrupan por clustering espectral, sin usar las etiquetas de OpenAlex. Cada grupo se describe por sus conexiones con los demás grupos y por el promedio de sus disciplinas."},
    {"c": "Historia con GRU", "t": "Memoria temporal (GRU)",
     "d": "Una red recurrente recorre los últimos 5 años de cada disciplina y los últimos 8 de cada grupo: capta hacia dónde se viene moviendo."},
    {"c": "Predictor por horizonte", "t": "Predictor latente a 1, 3 y 5 años",
     "d": "Predice la <b>representación</b> futura, no el grafo: primero la del grupo, y con esa información la de cada disciplina. Un mismo predictor sirve para los tres horizontes."},
    {"c": "Encoder objetivo (EMA)", "t": "Encoder objetivo con promedio móvil",
     "d": "La representación real del año futuro la calcula una copia del encoder que se actualiza lentamente (EMA) y sin gradiente. Es el mecanismo estándar de JEPA para no colapsar."},
    {"c": "Pérdida latente + VICReg", "t": "Pérdida en el espacio latente",
     "d": "Se compara la representación predicha con la real. VICReg agrega varianza y decorrelación para que las representaciones no se vuelvan todas iguales. Nada se reconstruye: es no generativo."},
    {"c": "Sonda: qué pares convergen", "t": "Sonda de convergencias",
     "d": "Con las representaciones congeladas, un modelo de árboles (GBM) aprende qué pares que hoy no están conectados se conectan en los años siguientes. Se combina con heurísticas clásicas de grafos (Katz, Adamic-Adar)."},
]

FLUJO = {
    "c": "<b>Ciencia.</b> % de trabajos científicos con IA en cada disciplina (OpenAlex). Creció de 1,2% en 2015 a 2,6% en 2025. Proyección validada con curvas S; el H-JEPA anticipa qué disciplinas convergen entre sí.",
    "g": "<b>Desarrollo.</b> 7,7 millones de PRs de agentes de código (AIDev). Cerca de 1 de cada 5 proyectos pone IA en el producto, con diferencias estables entre industrias. Es una muestra de quienes ya usan agentes.",
    "e": "<b>Empresas.</b> % de empresas con IA por país y sector (Eurostat). Saltó de 8% en 2023 a 20% en 2025: un cambio de régimen que ningún modelo anticipó.",
    "ce": "<b>Ciencia → Empresas: no anticipa.</b> La IA en la investigación de un sector no se relaciona con cuánto la usan sus empresas en 2025 (ρ = 0,22, p = 0,18), y la relación se debilita cuanto más atrás se mira. El cuello de botella está en la <b>transferencia</b>, no en la producción de conocimiento.",
    "ge": "<b>Desarrollo → Empresas: relación moderada, no significativa.</b> Las industrias que más construyen IA en GitHub tienden a tener más empresas que la usan (ρ = 0,45, p ≈ 0,09, 11 sectores). Medios y marketing usan mucha IA pero construyen poca: probablemente la compran.",
    "cg": "<b>Ciencia → Desarrollo: otra lógica.</b> En la ciencia crece la IA en las disciplinas humanas e institucionales; en GitHub, la IA dentro del producto se concentra en ciencia, energía, finanzas y RR. HH. Las tres fuentes miden cosas distintas: coinciden poco y eso es información, no ruido.",
}


def main():
    D = {}
    g = json.load(open("eca/benchmarks/investigacion_global.json"))
    D["global"] = {"serie": {int(k): r(v, 3) for k, v in g["serie_global_pct"].items()}, "p2030": 5.0, "p10": 3.1, "p90": 11.9}
    p = pd.read_csv("outputs/ia_proyeccion_2030.csv")
    camp = {}
    for x in p.itertuples():
        c = camp.setdefault(x.campo, [0] * 6)
        c[0] += x.trabajos_2025
        for i, v in enumerate([x.penetracion_2020, x.penetracion_2025, x.proyeccion_2030, x.p10_2030, x.p90_2030], 1):
            c[i] += x.trabajos_2025 * v
    D["campos"] = sorted([[k] + [r(v / c[0]) for v in c[1:]] for k, c in camp.items()], key=lambda z: -z[3])

    # explorador: tres definiciones por disciplina
    ro = np.load("data/openalex_ia_objeto_herramienta.npz", allow_pickle=True)
    sf = np.load("data/openalex_subfields.npz", allow_pickle=True)
    tot = np.load("data/openalex_subfield_totals.npz", allow_pickle=True)
    years = [int(y) for y in ro["years"]]
    ids = list(ro["ids"])
    ai = ids.index("1702")
    N, B, A = ro["N"], ro["B"], ro["A"]
    defs = {"o": (sf["W"][:len(years), ai, :] + .5) / (tot["N"][:len(years)] + 1), "h": (B + .5) / (N + 1), "b": (A + .5) / (N + 1)}
    q = g["intervalo_80_logit"]
    t25 = years.index(2025)
    campo_de = dict(zip(p.subcampo, p.campo))
    ok = [i for i in range(len(ids)) if N[t25, i] >= 1000 and i != ai]
    disc = []
    for i in ok:
        d = {"n": str(ro["names"][i]), "c": campo_de.get(str(ro["names"][i]), ""), "w": int(N[t25, i]), "p": {}}
        for k, P in defs.items():
            L = lg(P[:, i:i + 1])
            c = L[t25, 0] + 5 * pend(L, t25)[0]
            d[k] = [r(v * 100, 3) for v in P[:, i]]
            d["p"][k] = [r(il(c) * 100, 3), r(il(c + q[0]) * 100, 3), r(il(c + q[1]) * 100, 3)]
        disc.append(d)
    nombres = [str(x) for x in sf["names"]]
    gi_ = {n: i for i, n in enumerate(nombres)}
    for d in disc:
        d["g"] = gi_[d["n"]]
    D["disc"], D["anios"], D["nombres"] = disc, years, nombres
    f = pd.read_csv("outputs/forecast_2029_puentes.csv")
    D["conv"] = [[gi_[x.subcampo_a], gi_[x.subcampo_b], int(x.rank), round(x.lift_actual * 100), round(x.lift_hace_5 * 100),
                  [gi_[k] for k in str(x.puentes).split("; ") if k in gi_], int(x.n_puentes)] for x in f.itertuples()]
    D["ind"] = {k: {"nace": v["nace"], "sub": v["subcampos"]} for k, v in datos.industrias().items()}

    # empresas
    eu = pd.read_csv("eca/benchmarks/empresas_eurostat.csv")
    sect = [[c, s] for c, s in eu[["nace", "sector"]].drop_duplicates().itertuples(index=False) if c != "C10-S951_X_K"]
    v = {}
    for (pa, c), gg in eu.groupby(["pais", "nace"]):
        s = dict(zip(gg.anio, gg.pct_empresas_ia))
        v.setdefault(pa, {})[c] = [r(s.get(y)) for y in (2021, 2023, 2024, 2025)]
    totales = eu[(eu.nace == "C10-S951_X_K") & (eu.anio == 2025)].set_index("pais")["pct_empresas_ia"]
    D["eu"] = {"sect": sect, "v": v, "tot": sorted([[k, r(x)] for k, x in totales.items() if k in PAISES], key=lambda z: -z[1])}
    D["paises"] = PAISES
    u = json.load(open("outputs/uso_empresas_resultados.json"))
    D["neg_inv"] = {k: x for k, x in u["anticipacion"].items() if int(k) in (2024, 2020, 2015, 2010)}

    # GitHub
    gi = pd.read_csv("eca/benchmarks/github_industrias.csv", index_col=0)
    D["gh"] = sorted([[k, r(x.tasa_ia_titulos * 100, 1), r(x.tasa_ia_librerias * 100, 1), int(x.repos_con_manifiesto)]
                      for k, x in gi.iterrows()], key=lambda z: -(z[2] or 0))
    D["cruces"] = {}
    for key, fpct, flift in [("t", "outputs/github_cruces_pct.csv", "outputs/github_cruces_lift.csv"),
                             ("l", "outputs/librerias_cruces_pct.csv", "outputs/librerias_cruces_pct.csv")]:
        pc = pd.read_csv(fpct, index_col=0)
        n = (pd.read_csv(flift, index_col=0)["n_repos_ia"] if "n_repos_ia" in pd.read_csv(flift, index_col=0) else pc.pop("n_repos_ia"))
        pc = pc.drop(columns=[c for c in ["n_repos_ia"] if c in pc])
        cnt = (pc.mul(n, axis=0)).round().astype(int)
        D["cruces"][key] = {"cols": list(pc.columns), "base": [r(x, 4) for x in (cnt.sum() / n.sum())],
                            "v": {i: cnt.loc[i].tolist() for i in pc.index}, "n": {i: int(n[i]) for i in pc.index}}
    lr = json.load(open("outputs/librerias_resultados.json"))
    D["cohortes"] = {"tasa": lr["cohortes"]["tasa_total"], "n": lr["cohortes"]["n"], "fam": lr["cohortes"]["familias"]}
    D["impl"] = datos.implementaciones()
    D["pendientes"] = {}
    for ind, meta in datos.industrias().items():
        if meta["nace"]:
            try:
                D["pendientes"][ind] = r(pendiente_sector(meta["nace"]), 4)
            except ValueError:
                pass

    # rigor
    rg = json.load(open("outputs/rigor_resultados.json"))
    D["rigor"] = rg
    bs = [c["bootstrap"]["H-JEPA + heurísticas − Heurísticas (GBM)"] for c in rg["cortes"].values()]
    n_sig = sum(b["ic95"][0] > 0 for b in bs)
    dif = np.mean([b["diff"] for b in bs])
    D["convTitulo"] = (f"¿El H-JEPA anticipa convergencias? Combinado con heurísticas mejora en {n_sig} de {len(bs)} ventanas"
                       if n_sig else "¿El H-JEPA anticipa convergencias? La ventaja no es significativa")
    ab = rg["ablaciones"]
    base = ab.get("H-JEPA completo", {}).get("AUC_modelo")
    partes = [f"{k.lower()}: {v['AUC_modelo'] - base:+.3f}".replace(".", ",") for k, v in ab.items() if k != "H-JEPA completo"]
    D["ablNota"] = ("Cambio frente al modelo completo: " + "; ".join(partes) + ".") if partes else ""
    rob = json.load(open("outputs/robustez_resultados.json"))
    h = rob["definiciones"]["herramienta"]
    D["arq"], D["flujo"] = ARQ, FLUJO
    D["evidencia"] = [
        ["", "Funcionó en la aceleración: curva S", "De 2020 a 2025 erró un 27% (mediana por disciplina), contra 47% de suponer que nada cambia. De 2015 a 2020 no le ganó a la persistencia (40% contra 36%): por eso el rango de 2030 es amplio."],
        ["", "Robusto: IA como herramienta", f"Contando solo trabajos cuyo tema central es la disciplina y la IA es secundaria, el crecimiento se mantiene: {h['pct_2025']:.1f}% en 2025 → {h['proyeccion_2030']:.1f}% en 2030. El orden de las disciplinas coincide en un 94%.".replace(".", ",", 2)],
        ["", "Funcionó, por poco: H-JEPA + heurísticas", f"Mejora la AUC frente a las heurísticas solas en {n_sig} de {len(bs)} cortes temporales con intervalo del 95% por encima de cero (diferencia media {dif:+.3f}). Es evidencia inicial de que las representaciones jerárquicas aportan información complementaria, no de superioridad.".replace(".", ",", 1)],
        ["", "Funcionó: mapa de cruces en GitHub", "Dos mediciones independientes (títulos y librerías) ordenan las industrias casi igual (ρ = 0,78)."],
        ["no", "No funcionó: ciencia → empresas", "La IA en la investigación de un sector no anticipa su adopción empresarial (ρ ≤ 0,22, no significativa)."],
        ["no", "No funcionó: H-JEPA solo", "Sin heurísticas, el H-JEPA no supera a un GBM con heurísticas clásicas en ningún corte, y a Katz solo en los dos más recientes. El enmascarado de aristas no aportó: sin él la AUC sube 0,010."],
        ["no", "No se anticipó: el salto posterior a 2020", "Ningún modelo aprendido anticipó la aceleración de los modelos de lenguaje ni el salto empresarial de 2023 a 2025. Ante otro cambio de régimen, las proyecciones lo van a subestimar."],
        ["lim", "Limitación: qué es una convergencia", "Se mide como co-ocurrencia por encima del azar. Falta validar con especialistas y con citas cruzadas que sean convergencias científicas reales."],
        ["lim", "Limitación: muestras sesgadas", "GitHub muestra solo repos públicos que ya usan agentes de código, durante 11 meses. Eurostat mide uso declarado. Las tres fuentes no son mediciones de la misma variable."],
        ["lim", "Limitación: probabilidades no calibradas", "Los puntajes de convergencia ordenan pero no son probabilidades. Por eso se reporta Precision@K, que es lo que necesita quien mira las primeras recomendaciones."],
    ]
    html = open("docs/_plantilla.html", encoding="utf-8").read()
    dat = json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    open("docs/index.html", "w", encoding="utf-8").write(html.replace("__DATOS__", dat))
    print("docs/index.html", round(len(dat) / 1024), "KB de datos")


if __name__ == "__main__":
    main()
