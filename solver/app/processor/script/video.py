import glob
import sys
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import matplotlib.colors as mcolors
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

N_LEVELS_HEATMAP = 31
N_LEVELS_CONTOUR = 5
CMAP_HEATMAP = "inferno"

experiment_path = ""
if (len(sys.argv) != 2):
    print("Expected arguments: surface_density_to_video.exe experiment_path")

    experiment_path = os.getcwd()
else:
    experiment_path = sys.argv[1]

print(f"experiment_path: {experiment_path}")
CSV_PATH = f"{experiment_path}\\processing\\surface_density_diff_*.csv"

# 1. Список файлов (отсортированный, чтобы кадры шли по порядку)
_NUM_RE = re.compile(r'(\d+)')
def natural_key(path: str):
    """Ключ для естественной сортировки по имени файла."""
    name = os.path.basename(path)
    return [int(p) if p.isdigit() else p.lower()
            for p in _NUM_RE.split(name)]
files = sorted(glob.glob(CSV_PATH), key=natural_key)

# 2. Фигура и оси
fig, ax = plt.subplots(figsize=(8, 7))
x = None
y = None
c = None
cf = None
levels_heatmap = None
levels_contour = None
norm = None

def update(frame):
    global x, y
    global c, cf
    global norm, levels_contour, levels_heatmap
    # Читаем текущий файл
    df = pd.read_csv(files[frame])
    value = df["surface_density"].to_numpy()

    # Обновляем график
    if c is None:
        # лог-равномерные уровни
        norm   = mcolors.SymLogNorm(linthresh=0.15, vmin=value.min(), vmax=value.max())
        # norm   = mcolors.CenteredNorm(halfrange=1, vcenter=0)
        levels_heatmap = norm.inverse(np.linspace(0, 1, N_LEVELS_HEATMAP))
        levels_contour = norm.inverse(np.linspace(0, 1, N_LEVELS_CONTOUR))

        r     = df["r"].to_numpy()
        phi   = df["phi"].to_numpy()

        # --- 2. Перевод в декартовы координаты ---
        x = r * np.cos(phi)
        y = r * np.sin(phi)

        ax.set_xlim(left=-2,right=2)
        ax.set_ylim(bottom=-2,top=2)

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
        cb.set_label("surface_density diff")

        ax.set_aspect("equal")
        ax.set_xlabel("x = r·cos(phi)")
        ax.set_ylabel("y = r·sin(phi)")

        fig.tight_layout()
    else:
        # В функции обновления кадра:
        c.remove()
        cf.remove()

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

    ax.set_title(f"file={files[frame][-7:-4]}")

    # ax.set_title(f"Frame {frame+1}/{len(files)}")
    print(f"frame: {frame+1}/{len(files)}")
    return c, cf, ax,

# 3. Создание анимации
ani = FuncAnimation(fig, update, frames=len(files), interval=200, blit=False)

# 4. Сохранение
if FFMpegWriter.isAvailable():
    # Для MP4 (нужен FFmpeg):
    ani.save('animation.mp4', writer=FFMpegWriter(fps=5))

# Для GIF (проще, но качество хуже):
ani.save('animation.gif', writer=PillowWriter(fps=5))