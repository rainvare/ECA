"""Prueba: ¿la IA en la investigación anticipa el uso de IA en las empresas?

Datos
  - Investigación: penetración de IA por subcampo de OpenAlex (1995–2025).
  - Uso en empresas: Eurostat isoc_eb_ain2, % de empresas (10+ empleados) que usan
    al menos una tecnología de IA, por país y sector NACE (2021, 2023, 2024, 2025).

Puente: una correspondencia manual sector NACE -> subcampos de OpenAlex
(CROSSWALK). La señal de investigación de un sector es la penetración de IA
promedio de sus subcampos, ponderada por volumen de trabajos.

Pruebas
  1. Anticipación (UE27, corte transversal): correlación de Spearman entre la
     señal de investigación en el año 2025-k y el uso empresarial en 2025, para
     k = 0..15. Significancia con un test de permutación: se reasigna al azar qué
     subcampos le tocan a cada sector (misma cantidad) 2.000 veces.
  2. Predicción fuera de muestra (panel país × sector): se predice el uso en 2025
     con información hasta 2023 (2 años) y hasta 2024 (1 año), con y sin la señal
     de investigación. Error absoluto medio en puntos porcentuales.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV

CROSSWALK = {
    "C10-C12": ["Food Science", "Nutrition and Dietetics"],
    "C13-C15": ["Industrial and Manufacturing Engineering", "Polymers and Plastics"],
    "C16-C18": ["Forestry", "Media Technology"],
    "C19": ["Fuel Technology", "Process Chemistry and Technology"],
    "C20": ["Process Chemistry and Technology", "Materials Chemistry", "Catalysis", "Organic Chemistry"],
    "C21": ["Drug Discovery", "Pharmaceutical Science", "Pharmacology"],
    "C22_C23": ["Polymers and Plastics", "Ceramics and Composites"],
    "C24_C25": ["Metals and Alloys", "Mechanics of Materials"],
    "C26": ["Electrical and Electronic Engineering", "Hardware and Architecture",
            "Electronic, Optical and Magnetic Materials", "Instrumentation"],
    "C27_C28": ["Mechanical Engineering", "Control and Systems Engineering",
                "Industrial and Manufacturing Engineering"],
    "C29_C30": ["Automotive Engineering", "Aerospace Engineering"],
    "C31-C33": ["Industrial and Manufacturing Engineering", "Safety, Risk, Reliability and Quality"],
    "D35": ["Energy Engineering and Power Technology",
            "Renewable Energy, Sustainability and the Environment", "General Energy"],
    "E": ["Water Science and Technology", "Waste Management and Disposal", "Environmental Engineering"],
    "F": ["Building and Construction", "Civil and Structural Engineering", "Architecture"],
    "G45": ["Automotive Engineering", "Marketing"],
    "G46": ["Marketing", "Management Science and Operations Research"],
    "G47": ["Marketing"],
    "H": ["Transportation", "Management Science and Operations Research"],
    "I55": ["Tourism, Leisure and Hospitality Management"],
    "J58-J60": ["Communication", "Media Technology", "Library and Information Sciences"],
    "J61": ["Computer Networks and Communications", "Signal Processing"],
    "J62_J63": ["Software", "Information Systems", "Computer Science Applications"],
    "L68": ["Urban Studies", "Geography, Planning and Development"],
    "M69-M71": ["Law", "Accounting", "Strategy and Management", "Architecture"],
    "M73-M75": ["Marketing", "Small Animals"],
    "N77-N82_X_N79": ["Organizational Behavior and Human Resource Management",
                      "Information Systems and Management"],
    "N79": ["Tourism, Leisure and Hospitality Management"],
    "M72": None,  # I+D: se usa la penetración global de toda la ciencia
}
EU27 = ["BE", "BG", "CZ", "DK", "DE", "EE", "IE", "EL", "ES", "FR", "HR", "IT", "CY", "LV",
        "LT", "LU", "HU", "MT", "NL", "AT", "PL", "PT", "RO", "SI", "SK", "FI", "SE"]


# ------------------------------------------------------------------ datos
def load_eurostat(path):
    d = json.load(open(path))
    dims, size = d["id"], d["size"]
    idx = {k: d["dimension"][k]["category"]["index"] for k in dims}
    inv = {k: {v: c for c, v in idx[k].items()} for k in dims}
    out = {}
    for flat, val in d["value"].items():
        flat = int(flat)
        coords = []
        for s in reversed(size):
            coords.append(flat % s)
            flat //= s
        coords = dict(zip(dims, reversed(coords)))
        key = (inv["geo"][coords["geo"]], inv["nace_r2"][coords["nace_r2"]], int(inv["time"][coords["time"]]))
        out[key] = float(val)
    return out


def research_signal(sub_npz, tot_npz):
    d = np.load(sub_npz, allow_pickle=True)
    n = np.load(tot_npz, allow_pickle=True)
    names = list(d["names"])
    ai = list(d["ids"]).index("1702")
    W, N = d["W"].astype(float), n["N"].astype(float)
    years = [int(y) for y in d["years"]]
    pen = W[:, ai, :]
    sig = {}
    for sec, subs in CROSSWALK.items():
        if subs is None:
            mask = np.ones(len(names), bool)
            mask[ai] = False
        else:
            mask = np.isin(names, subs)
            assert mask.sum() == len(subs), (sec, subs)
        sig[sec] = (pen[:, mask].sum(1) + 0.5) / (N[:, mask].sum(1) + 1)
    return sig, years, (pen, N, names, ai)


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def inv_logit(x):
    return 1 / (1 + np.exp(-x))


# ------------------------------------------------------- prueba 1: anticipación
def lead_test(use, sig, years, raw, n_perm=2000, seed=0):
    rng = np.random.default_rng(seed)
    pen, N, names, ai = raw
    secs = [s for s in CROSSWALK if ("EU27_2020", s, 2025) in use and CROSSWALK[s] is not None]
    y25 = np.array([use[("EU27_2020", s, 2025)] for s in secs])
    g = np.array([logit(use[("EU27_2020", s, 2025)] / 100) - logit(use[("EU27_2020", s, 2021)] / 100)
                  for s in secs])
    sizes = [len(CROSSWALK[s]) for s in secs]
    pool = np.array([i for i in range(len(names)) if i != ai and N[-1, i] >= 1000])
    res = {}
    for k in range(0, 16):
        t = years.index(2025 - k)
        x = np.array([sig[s][t] for s in secs])
        rho_lvl = spearmanr(x, y25)[0]
        rho_gro = spearmanr(x, g)[0]
        null_lvl, null_gro = [], []
        for _ in range(n_perm):
            xs = []
            for m in sizes:
                pick = rng.choice(pool, m, replace=False)
                xs.append((pen[t, pick].sum() + 0.5) / (N[t, pick].sum() + 1))
            null_lvl.append(spearmanr(xs, y25)[0])
            null_gro.append(spearmanr(xs, g)[0])
        res[2025 - k] = dict(
            rho_nivel=round(float(rho_lvl), 3),
            p_nivel=round(float((np.array(null_lvl) >= rho_lvl).mean()), 4),
            rho_crecimiento=round(float(rho_gro), 3),
            p_crecimiento=round(float((np.array(null_gro) >= rho_gro).mean()), 4))
    return secs, res


# ------------------------------------------------------- prueba 2: predicción
def panel_rows(use, sig, years, origin, target, geos, lag):
    rows = []
    for g in geos:
        for s in CROSSWALK:
            need = [(g, s, origin), (g, s, target), (g, s, 2021)]
            if not all(k in use for k in need):
                continue
            a0 = use[(g, s, origin)] / 100
            a21 = use[(g, s, 2021)] / 100
            eu0 = use.get(("EU27_2020", s, origin), np.nan) / 100
            t = years.index(origin - lag)
            t5 = years.index(origin - lag - 5)
            r = sig[s][t]
            r_gro = logit(sig[s][t]) - logit(sig[s][t5])
            ctry = use.get((g, "C10-S951_X_K", origin), np.nan) / 100
            rows.append(dict(geo=g, sec=s, a0=a0, a21=a21, eu0=eu0, ctry=ctry, r=r, r_gro=r_gro,
                             y=use[(g, s, target)] / 100))
    return rows


def features(rows, origin, with_research):
    f = []
    for r in rows:
        span = max(origin - 2021, 1)
        slope = (logit(r["a0"]) - logit(r["a21"])) / span
        x = [logit(r["a0"]), slope, logit(r["ctry"]) if np.isfinite(r["ctry"]) else logit(r["a0"]),
             logit(r["eu0"]) if np.isfinite(r["eu0"]) else logit(r["a0"])]
        if with_research:
            x += [logit(r["r"]), r["r_gro"]]
        f.append(x)
    return np.array(f)


def predict_test(use, sig, years, lag=5):
    geos = [g for g in EU27 + ["NO", "TR", "RS", "MK", "BA", "ME", "AL"]]
    out = {}
    # entrenamiento: transición 2021->2023 (h=2) para predecir 2023->2025 (h=2)
    #                transición 2023->2024 (h=1) para predecir 2024->2025 (h=1)
    for tr_o, tr_t, te_o, te_t in [(2021, 2023, 2023, 2025), (2023, 2024, 2024, 2025)]:
        tr = panel_rows(use, sig, years, tr_o, tr_t, geos, lag)
        te = panel_rows(use, sig, years, te_o, te_t, geos, lag)
        ytr = np.array([logit(r["y"]) - logit(r["a0"]) for r in tr])
        y_true = np.array([r["y"] for r in te])
        a0 = np.array([r["a0"] for r in te])
        preds = {"Persistencia": a0}
        # tendencia propia (logit) desde 2021; con origen 2021 no hay pendiente -> usa la del entrenamiento
        if te_o > 2021:
            sl = np.array([(logit(r["a0"]) - logit(r["a21"])) / (te_o - 2021) for r in te])
            preds["Tendencia propia (curva S)"] = inv_logit(logit(a0) + sl * (te_t - te_o))
        for name, wr in [("Panel sin investigación", False), ("Panel + señal de investigación", True)]:
            m = RidgeCV(alphas=np.logspace(-3, 3, 20)).fit(features(tr, tr_o, wr), ytr)
            preds[name] = inv_logit(logit(a0) + m.predict(features(te, te_o, wr)))
            if wr:
                coef = dict(zip(["nivel", "pendiente", "país", "sector_UE", "investigación",
                                 "crec_investigación"], np.round(m.coef_, 3).tolist()))
        key = f"{te_o}->{te_t}"
        out[key] = {"n": len(te), "coef_modelo_con_investigación": coef, "metodos": {}}
        for k, p in preds.items():
            out[key]["metodos"][k] = dict(
                MAE_pp=round(float(np.mean(np.abs(p - y_true)) * 100), 3),
                sesgo_pp=round(float(np.mean(p - y_true) * 100), 3))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eurostat", default="data/eurostat/isoc_eb_ain2_E_AI_TANY.json")
    p.add_argument("--subfields", default="data/openalex_subfields.npz")
    p.add_argument("--totals", default="data/openalex_subfield_totals.npz")
    p.add_argument("--perm", type=int, default=2000)
    p.add_argument("--out", default="outputs/uso_empresas_resultados.json")
    a = p.parse_args()
    use = load_eurostat(a.eurostat)
    sig, years, raw = research_signal(a.subfields, a.totals)

    secs, lead = lead_test(use, sig, years, raw, a.perm)
    print("Prueba 1 — anticipación (UE27, n sectores =", len(secs), ")")
    for y, r in lead.items():
        print(f"  investigación {y} vs uso 2025: rho nivel={r['rho_nivel']:+.2f} (p={r['p_nivel']:.3f})"
              f"  rho crecimiento 21-25={r['rho_crecimiento']:+.2f} (p={r['p_crecimiento']:.3f})")

    pred = {lag: predict_test(use, sig, years, lag) for lag in (0, 3, 5, 8)}
    print("\nPrueba 2 — predicción fuera de muestra del uso en 2025")
    for lag, res in pred.items():
        for h, r in res.items():
            print(f"  rezago {lag}  {h} (n={r['n']}):  " + "  ".join(
                f"{k}={v['MAE_pp']:.2f}pp" for k, v in r["metodos"].items()))
    eu = {s: {y: use.get(("EU27_2020", s, y)) for y in (2021, 2023, 2024, 2025)} for s in CROSSWALK}
    json.dump(dict(anticipacion=lead, prediccion=pred, uso_UE27=eu, sectores_prueba1=secs),
              open(a.out, "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
