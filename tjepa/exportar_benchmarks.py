"""Exporta los resultados del proyecto a archivos livianos que usa la librería `eca`."""
import json

import pandas as pd

from tjepa.uso_empresas import load_eurostat

OUT = "eca/benchmarks/"
NACE = {
    "C10-S951_X_K": "Total (sin finanzas)", "C10-C12": "Alimentos, bebidas y tabaco", "C13-C15": "Textil y confección",
    "C16-C18": "Madera, papel e imprenta", "C19": "Refinación de petróleo", "C20": "Química", "C21": "Farmacéutica",
    "C22_C23": "Caucho, plástico y minerales", "C24_C25": "Metales", "C26": "Electrónica", "C27_C28": "Maquinaria y equipos eléctricos",
    "C29_C30": "Vehículos y transporte", "C31-C33": "Muebles y reparación", "D35": "Energía", "E": "Agua y residuos",
    "F": "Construcción", "G45": "Comercio automotor", "G46": "Comercio mayorista", "G47": "Comercio minorista",
    "H": "Transporte y almacenamiento", "I55": "Alojamiento", "J58-J60": "Edición y medios", "J61": "Telecomunicaciones",
    "J62_J63": "Programación y servicios de información", "L68": "Inmobiliario", "M69-M71": "Legal, contable, consultoría e ingeniería",
    "M72": "Investigación y desarrollo", "M73-M75": "Publicidad, estudios de mercado y veterinaria",
    "N77-N82_X_N79": "Servicios administrativos y de apoyo", "N79": "Agencias de viajes"}


def main():
    # investigación por subcampo y serie global
    p = pd.read_csv("outputs/ia_proyeccion_2030.csv")
    p.to_csv(OUT + "investigacion_subcampos.csv", index=False)
    bt = json.load(open("outputs/ia_backtest.json"))
    json.dump({"serie_global_pct": bt["global"], "backtests": bt["backtests"],
               "modelo_elegido": bt["modelo_elegido"], "intervalo_80_logit": bt["intervalo_80_logit"]},
              open(OUT + "investigacion_global.json", "w"), indent=1, ensure_ascii=False)
    # empresas (Eurostat): todos los países y sectores
    use = load_eurostat("data/eurostat/isoc_eb_ain2_E_AI_TANY.json")
    rows = [dict(pais=g, nace=s, sector=NACE.get(s, s), anio=y, pct_empresas_ia=v)
            for (g, s, y), v in use.items() if s in NACE]
    pd.DataFrame(rows).sort_values(["pais", "nace", "anio"]).to_csv(OUT + "empresas_eurostat.csv", index=False)
    # GitHub: industrias y cruces
    g = json.load(open("outputs/github_resultados.json"))["tasa_ia_total"]
    lib = pd.read_csv("outputs/librerias_por_industria.csv", index_col=0)
    ind = pd.DataFrame(g).T.rename(columns={"mean": "tasa_ia_titulos", "size": "repos_clasificados"})
    ind = ind.join(lib.rename(columns={"lib_ia": "tasa_ia_librerias", "n": "repos_con_manifiesto", "n_ia": "repos_con_lib_ia"}), how="outer")
    ind.index.name = "industria"
    ind.round(4).to_csv(OUT + "github_industrias.csv")
    pct = pd.read_csv("outputs/github_cruces_pct.csv", index_col=0)
    lift = pd.read_csv("outputs/github_cruces_lift.csv", index_col=0)
    n_t = lift.pop("n_repos_ia")
    cr = pct.stack().rename("pct").to_frame().join(lift.stack().rename("lift"))
    cr["n_repos_ia"] = [int(n_t[i]) for i, _ in cr.index]
    cr.index.names = ["industria", "aplicacion"]
    cr.round(3).to_csv(OUT + "github_cruces_aplicaciones.csv")
    lp = pd.read_csv("outputs/librerias_cruces_pct.csv", index_col=0)
    n_l = lp.pop("n_repos_ia")
    ll = pd.read_csv("outputs/librerias_cruces_lift.csv", index_col=0)
    cl = lp.stack().rename("pct").to_frame().join(ll.stack().rename("lift"))
    cl["n_repos_ia"] = [int(n_l[i]) for i, _ in cl.index]
    cl.index.names = ["industria", "familia_libreria"]
    cl.round(3).to_csv(OUT + "github_cruces_librerias.csv")
    # convergencias H-JEPA hacia 2029 (top 500)
    f = pd.read_csv("outputs/forecast_2029_puentes.csv").head(500)
    f.drop(columns=["explicacion"]).to_csv(OUT + "convergencias_2029.csv", index=False)
    print("exportado")


if __name__ == "__main__":
    main()
