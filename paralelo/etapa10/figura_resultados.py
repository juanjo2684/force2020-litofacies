"""Figura del informe: puntaje por modelo en el pliegue 0 y en la prueba, con IC 95%.

Lee solo paralelo/etapa10/cifras_finales.csv (P01-P05 y T01-T05); no calcula nada nuevo.
Uso: python figura_resultados.py <raiz_repo>
"""
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1])
rows = {r["id"]: r for r in csv.DictReader(open(ROOT / "paralelo/etapa10/cifras_finales.csv", encoding="utf-8"))}


def parse(cid):
    a, lo, hi = map(float, re.findall(r"-?\d+\.\d+", rows[cid]["valor"])[:3])
    return a, lo, hi


models = ["CNN con contexto", "BiLSTM", "CNN sin contexto", "Regresión logística", "Constante"]
fold0 = [parse(f"P0{i}") for i in range(1, 6)]
test = [parse(f"T0{i}") for i in range(1, 6)]

blue, orange, ink, muted, grid = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)

for k, (name, series, color, marker, dy) in enumerate([
        ("pliegue 0 (20 pozos, usados en el diseño)", fold0, blue, "o", -0.14),
        ("prueba (22 pozos no vistos, uso único)", test, orange, "s", 0.14)]):
    for i, (a, lo, hi) in enumerate(series):
        y = i + dy
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(a, y, marker=marker, ms=7, color=color, mec="white", mew=1.5, zorder=3,
                label=name if i == 0 else None)
        ax.text(hi + 0.012, y, f"{a:.3f}".replace("-", "\u2212"), va="center", ha="left", fontsize=7.5, color=ink)

ax.set_yticks(range(len(models)))
ax.set_yticklabels(models, color=ink)
ax.invert_yaxis()
ax.set_xlabel("puntaje promedio por pozo (más alto es mejor; 0 es perfecto)", color=muted)
ax.set_xlim(-1.45, -0.45)
ax.grid(axis="x", color=grid, lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(muted)
ax.tick_params(axis="x", colors=muted)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8)
fig.tight_layout()
out = ROOT / "informe/figuras/etapa10_pliegue0_prueba.png"
fig.savefig(out, facecolor="white")
print(out)
