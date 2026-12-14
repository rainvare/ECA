"""Librerías de IA por industria: % de repos (con manifiesto) que declaran cada familia."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from tjepa.github_librerias import LIBRERIAS

FAMS = list(LIBRERIAS)
r = json.load(open("outputs/librerias_resultados.json"))
t = pd.DataFrame(r["por_industria"]).T
t = t[t["n"] >= 30].sort_values("lib_ia", ascending=False)
lift = pd.read_csv("outputs/librerias_cruces_lift.csv", index_col=0)
pct = pd.read_csv("outputs/librerias_cruces_pct.csv", index_col=0)
n_ia = pct.pop("n_repos_ia")
cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9fc3ee", "#257de0", "#0b3d7a"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
fig = plt.figure(figsize=(12.5, 8.6), dpi=150)
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 3.6], height_ratios=[3.2, 1], wspace=0.05, hspace=0.42)
ax0, ax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
y = np.arange(len(t))
colors = ["#9c9c9c" if k.startswith("Referencia") else "#257de0" for k in t.index]
ax0.barh(y, t["lib_ia"] * 100, color=colors, height=0.62)
for i, v in enumerate(t["lib_ia"]):
    ax0.text(v * 100 + 0.6, i, f"{v * 100:.0f}%", va="center", fontsize=8)
ax0.set_yticks(y)
ax0.set_yticklabels([f"{k}  ({int(t.loc[k, 'n'])})" for k in t.index])
ax0.set_ylim(len(t) - 0.5, -0.5)
ax0.set_xlim(0, 45)
ax0.set_xticks([])
for s in ["top", "right", "bottom"]:
    ax0.spines[s].set_visible(False)
ax0.set_title("Repos que declaran alguna\nlibrería de IA (n con manifiesto)", fontsize=9, loc="left", pad=40)
M = t[FAMS].to_numpy() * 100
ax.imshow(M, cmap=cmap, aspect="auto", vmin=0, vmax=30)
for i, ind in enumerate(t.index):
    for j, f in enumerate(FAMS):
        v = M[i, j]
        strong = (ind in lift.index and lift.loc[ind, f] >= 1.3 and pct.loc[ind, f] * n_ia[ind] >= 10)
        ax.text(j, i, f"{v:.0f}" + ("*" if strong else ""), ha="center", va="center", fontsize=8,
                color="white" if v > 18 else "#191919", fontweight="bold" if strong else "normal")
ax.set_xticks(range(len(FAMS)))
ax.set_xticklabels([f.replace(" de ", " de\n").replace(" y ", " y\n") for f in FAMS], fontsize=8)
ax.xaxis.tick_top()
ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("% de repos con cada familia de librería\n* = cruce distintivo entre los repos con IA (lift ≥ 1,3 y ≥ 10 repos)",
             fontsize=9, loc="left", pad=40)
# cohortes
ax2 = fig.add_subplot(gs[1, :])
co = pd.Series(r["cohortes"]["tasa_total"])
fam = pd.DataFrame(r["cohortes"]["familias"])
x = np.arange(len(co))
ax2.plot(x, co * 100, color="#191919", lw=2, marker="o", ms=4, label="Alguna librería de IA")
for f, c in zip(FAMS, ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]):
    ax2.plot(x, fam[f] * 100, color=c, lw=1.6, marker="o", ms=3, label=f)
ax2.set_xticks(x)
ax2.set_xticklabels([m[2:].replace("-", "/") for m in co.index], fontsize=8)
ax2.set_ylim(0, 32)
ax2.set_ylabel("% de repos", fontsize=8)
ax2.grid(axis="y", color="#e6e6e6")
for s in ["top", "right"]:
    ax2.spines[s].set_visible(False)
ax2.legend(ncol=6, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
ax2.set_title("Por cohorte: mes del primer PR de agente del repo (may-2025 tiene pocos repos)", fontsize=9, loc="left", pad=26)
fig.suptitle("Librerías de IA en repos con PRs de agentes de código, por industria (dependencias declaradas, diciembre 2026)",
             x=0.01, ha="left", fontsize=10.5, y=1.0)
fig.savefig("outputs/librerias_cruces.png", bbox_inches="tight")
