"""Mapa de cruces IA × industria (AIDev): % de repos con IA en el producto por tipo de aplicación."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

pct = pd.read_csv("outputs/github_cruces_pct.csv", index_col=0)
lift = pd.read_csv("outputs/github_cruces_lift.csv", index_col=0)
n = lift.pop("n_repos_ia")
tasa = pd.DataFrame(json.load(open("outputs/github_resultados.json"))["tasa_ia_total"]).T
order = tasa.sort_values("mean", ascending=False).index
pct = pct.loc[order]
cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9fc3ee", "#257de0", "#0b3d7a"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
fig, (ax0, ax) = plt.subplots(1, 2, figsize=(11.5, 8.2), dpi=150,
                              gridspec_kw={"width_ratios": [1.1, 4.2], "wspace": 0.04})
y = np.arange(len(order))
ax0.barh(y, tasa.loc[order, "mean"] * 100, color="#257de0", height=0.62)
for i, v in enumerate(tasa.loc[order, "mean"]):
    ax0.text(v * 100 + 0.4, i, f"{v * 100:.0f}%", va="center", fontsize=8, color="#191919")
ax0.set_yticks(y)
ax0.set_yticklabels([f"{k}  ({int(n[k])} con IA de {int(tasa.loc[k, 'size']):,})".replace(",", ".")
                     for k in order])
ax0.set_ylim(len(order) - 0.5, -0.5)
ax0.set_xlim(0, 22)
ax0.set_title("Repos que construyen\nIA en el producto", fontsize=9, loc="left", pad=44)
for s in ["top", "right", "bottom"]:
    ax0.spines[s].set_visible(False)
ax0.set_xticks([])
im = ax.imshow(pct.to_numpy() * 100, cmap=cmap, aspect="auto", vmin=0, vmax=60)
for i in range(pct.shape[0]):
    for j in range(pct.shape[1]):
        v = pct.iloc[i, j] * 100
        strong = lift.loc[pct.index[i], pct.columns[j]] >= 1.5 and v * n[pct.index[i]] / 100 >= 10
        ax.text(j, i, f"{v:.0f}" + ("*" if strong else ""), ha="center", va="center", fontsize=8,
                color="white" if v > 35 else "#191919", fontweight="bold" if strong else "normal")
ax.set_xticks(range(pct.shape[1]))
ax.set_xticklabels([c.replace(" (RAG/OCR)", "\n(RAG/OCR)").replace(" / ", " /\n").replace(" y ", " y\n")
                    for c in pct.columns], fontsize=8)
ax.xaxis.tick_top()
ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Tipo de aplicación: % de los repos con IA de cada industria\n* = cruce distintivo (lift ≥ 1,5 y ≥ 10 repos)",
             fontsize=9, loc="left", pad=44)
fig.suptitle("Cruces IA × industria en 957 mil repos con PRs de agentes de código (AIDev v5, may-2025 a mar-2026)",
             x=0.01, ha="left", fontsize=10.5, y=1.04)
fig.savefig("outputs/github_cruces.png", bbox_inches="tight")
