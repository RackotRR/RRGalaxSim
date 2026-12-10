#!/usr/bin/env python3
"""
Строит тепловую карту из CSV с колонками r,phi,surface_density.
Сетка неравномерная по r, регулярная по phi.
"""
import numpy as np
import pandas as pd
import sys
import os
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

experiment_path = ""
if (len(sys.argv) != 2):
    print("Expected arguments: surface_density_to_video.exe experiment_path")

    experiment_path = os.getcwd()
else:
    experiment_path = sys.argv[1]

print(f"experiment_path: {experiment_path}")

CSV_PATH = f"{experiment_path}\\processing\\surface_density_diff_000.csv"
OUT_PATH = "heatmap.png"       # куда сохранить картинку (None — не сохранять)
N_LEVELS_HEATMAP = 31
N_LEVELS_CONTOUR = 5
CMAP_HEATMAP = "inferno"
# CMAP_HEATMAP = "viridis"

# --- 1. Чтение ---
df = pd.read_csv(CSV_PATH)
r     = df["r"].to_numpy()
phi   = df["phi"].to_numpy()
value = df["surface_density"].to_numpy()

# лог-равномерные уровни
norm   = mcolors.SymLogNorm(linthresh=0.15, vmin=value.min(), vmax=value.max())
# norm   = mcolors.CenteredNorm(halfrange=1, vcenter=0)
levels_heatmap = norm.inverse(np.linspace(0, 1, N_LEVELS_HEATMAP))
levels_contour = norm.inverse(np.linspace(0, 1, N_LEVELS_CONTOUR))
# levels=N_LEVELS
# norm = mcolors.CenteredNorm()

# --- 2. Перевод в декартовы координаты ---
x = r * np.cos(phi)
y = r * np.sin(phi)

# --- 3. Рисуем ---
fig, ax = plt.subplots(figsize=(8, 8))
# fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"})
# ax.set_rlim(0, 1.5)
# ax.grid(False)
# ax.set_rticks([])
c = ax.tricontour(
    x, y, value,
    levels=levels_contour,
    colors="k", linewidths=0.3, alpha=0.7,
    norm=norm
)
cf = ax.tricontourf(
    x, y, value,
    levels=levels_heatmap,
    cmap=CMAP_HEATMAP,
    norm=norm
)
cb = fig.colorbar(cf, ax=ax)
cb.set_label("surface_density")

ax.set_aspect("equal")
ax.set_xlabel("x = r·cos(phi)")
ax.set_ylabel("y = r·sin(phi)")

fig.tight_layout()
if OUT_PATH:
    fig.savefig(OUT_PATH, dpi=150)
plt.show()