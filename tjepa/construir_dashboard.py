"""Arma docs/index.html: inyecta los resultados del proyecto en docs/_plantilla.html."""
import json
import math

import pandas as pd


def r(x, n=2):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def main():
    D = {}
    g = json.load(open("eca/benchmarks/investigacion_global.json"))
    D["global"] = {"serie": {int(k): r(v, 3) for k, v in g["serie_global_pct"].items()},
                   "p2030": 5.0, "p10": 3.1, "p90": 11.9}
    D["backtest_inv"] = {o: {m: {"err": r(v["error_relativo_mediano"], 3), "rho": r(v.get("spearman_crecimiento"), 2),
                                 "top20": v["top20_aciertos"]} for m, v in d.items()}
                         for o, d in g["backtests"].items()}
    p = pd.read_csv("outputs/ia_proyeccion_2030.csv")
    D["sub"] = [[x.subcampo, x.campo, int(x.trabajos_2025), r(x.penetracion_2020), r(x.penetracion_2025),
                 r(x.proyeccion_2030), r(x.p10_2030), r(x.p90_2030)] for x in p.itertuples()]
    camp = {}
    for x in p.itertuples():
        c = camp.setdefault(x.campo, [0, 0, 0, 0, 0, 0])
        w = x.trabajos_2025
        c[0] += w
        for i, v in enumerate([x.penetracion_2020, x.penetracion_2025, x.proyeccion_2030, x.p10_2030, x.p90_2030], 1):
            c[i] += w * v
    D["campos"] = sorted([[k] + [r(v / c[0]) for v in c[1:]] for k, c in camp.items()], key=lambda z: -z[3])
    hj = json.load(open("outputs/real_hjepa_multiseed.json"))
    D["hjepa"] = {h: {m: {k: v[0] for k, v in d.items()} for m, d in hh.items()} for h, hh in hj.items()}
    f = pd.read_csv("outputs/forecast_2029.csv")
    ai = f[(f.subcampo_a == "Artificial Intelligence") | (f.subcampo_b == "Artificial Intelligence")].head(12)
    D["conv_ia"] = [[x.subcampo_b if x.subcampo_a == "Artificial Intelligence" else x.subcampo_a, int(x.rank), r(x.prob, 3)]
                    for x in ai.itertuples()]
    D["conv_top"] = [[x.subcampo_a, x.subcampo_b, r(x.prob, 3), bool(x.entre_campos)] for x in f.head(12).itertuples()]
    eu = pd.read_csv("eca/benchmarks/empresas_eurostat.csv")
    e = eu[eu.pais == "EU27_2020"].pivot_table(index=["nace", "sector"], columns="anio", values="pct_empresas_ia").reset_index()
    D["eu_sect"] = sorted([[x.sector, r(x[2021]), r(x[2025])] for _, x in e.iterrows() if x.nace != "C10-S951_X_K"],
                          key=lambda z: -(z[2] or 0))
    tot = eu[(eu.nace == "C10-S951_X_K")].pivot_table(index="pais", columns="anio", values="pct_empresas_ia")
    D["eu_tot"] = {int(k): r(v) for k, v in tot.loc["EU27_2020"].items()}
    D["eu_paises"] = sorted([[k, r(v)] for k, v in tot[2025].dropna().items() if len(k) == 2], key=lambda z: -z[1])
    u = json.load(open("outputs/uso_empresas_resultados.json"))
    D["neg_inv"] = {k: v for k, v in u["anticipacion"].items() if int(k) in (2024, 2020, 2015, 2010)}
    gi = pd.read_csv("eca/benchmarks/github_industrias.csv", index_col=0)
    fams = ["API de modelos de lenguaje", "Orquestación y agentes", "RAG y bases vectoriales",
            "ML clásico y deep learning", "Visión y voz"]
    D["gh_fams"] = fams
    D["gh"] = sorted([[k, r(x.tasa_ia_titulos * 100, 1), r(x.tasa_ia_librerias * 100, 1), int(x.repos_con_manifiesto)]
                      + [r(x[f] * 100, 1) for f in fams] for k, x in gi.iterrows()], key=lambda z: -(z[2] or 0))
    ca = pd.read_csv("eca/benchmarks/github_cruces_aplicaciones.csv")
    D["apps"] = list(ca.aplicacion.unique())
    D["cruces"] = {k: {a: [r(v.pct * 100, 0), r(v.lift, 1)] for a, v in g_.set_index("aplicacion").iterrows()}
                   for k, g_ in ca.groupby("industria")}
    lr = json.load(open("outputs/librerias_resultados.json"))
    D["cohortes"] = {"tasa": lr["cohortes"]["tasa_total"], "n": lr["cohortes"]["n"], "fam": lr["cohortes"]["familias"]}
    D["bt_lib"] = lr["backtest_cohortes"]
    gr = json.load(open("outputs/github_resultados.json"))
    D["bt_gh"] = {"participacion": gr["backtest_participacion"], "tasa_ia": gr["backtest_tasa_ia"]}
    gv = json.load(open("outputs/github_vs_eurostat.json"))
    D["gh_vs_eu"] = {k: r(gv[k], 2) for k in ("rho_nivel", "p_nivel", "librerias_rho", "librerias_p", "api_llm_rho", "api_llm_p")}
    D["impl"] = json.load(open("eca/benchmarks/implementaciones.json"))
    html = open("docs/_plantilla.html", encoding="utf-8").read()
    datos = json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    open("docs/index.html", "w", encoding="utf-8").write(html.replace("__DATOS__", datos))
    print("docs/index.html", round(len(datos) / 1024), "KB de datos")


if __name__ == "__main__":
    main()
