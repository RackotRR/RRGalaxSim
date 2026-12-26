#!/usr/bin/env python3
"""
Скрипт читает CSV-файлы расчёта гравитационного потенциала (r, gx, gy, gz_),
сортирует их по времени, извлечённому из имени файла, и строит анимацию gx(r).
Сохраняет в MP4 через ffmpeg, при неудаче — в GIF.
Границы осей берутся из первого (самого раннего) файла, чтобы график не «прыгал».
"""

import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")  # без GUI, чтобы работало в headless-окружении
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
import numpy as np
import pandas as pd


def extract_time(path: str) -> float:
    """Достаёт числовое время из имени вида grav_axis_center_1000.0000000000.csv."""
    stem = os.path.splitext(os.path.basename(path))[0]
    token = stem.rsplit("_", 1)[-1]
    try:
        return float(token)
    except ValueError:
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*$", stem)
        if m:
            return float(m.group(1))
        raise ValueError(f"Не удалось извлечь время из имени: {path}")


def load_csv(path: str):
    """Читает CSV и возвращает массивы r, gx."""
    df = pd.read_csv(path, skipinitialspace=True)
    # нормализуем имена столбцов: убираем пробелы и хвостовые '_' (gz_ -> gz)
    df.columns = [c.strip().rstrip("_").strip() for c in df.columns]
    return df["r"].to_numpy(dtype=float), df["gx"].to_numpy(dtype=float)


def main(pattern: str):
    files = sorted(glob.glob(pattern), key=extract_time)
    if not files:
        print(f"Файлы по маске не найдены: {pattern}")
        sys.exit(1)

    times = [extract_time(f) for f in files]
    data = [load_csv(f) for f in files]
    print(f"Найдено {len(files)} файлов; время от {times[0]:g} до {times[-1]:g}")

    # --- границы осей по первому файлу (с небольшим запасом) ---
    r0, gx0 = data[0]
    r_min, r_max = float(np.min(r0)), float(np.max(r0))
    gx_min, gx_max = float(np.min(gx0)), float(np.max(gx0))

    r_pad = 0.02 * (r_max - r_min) if r_max > r_min else 1.0
    gx_pad = 0.05 * (gx_max - gx_min) if gx_max > gx_min else 1.0
    xlim = (r_min - r_pad, r_max + r_pad)
    ylim = (gx_min - gx_pad, gx_max + gx_pad)

    # --- фигура ---
    fig, ax = plt.subplots(figsize=(8, 6))
    (line,) = ax.plot([], [], lw=1.5, color="C0")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("r")
    ax.set_ylabel("gx")
    ax.grid(True, alpha=0.3)
    title = ax.set_title("")

    def update(i):
        r, gx = data[i]
        line.set_data(r, gx)
        title.set_text(f"t = {times[i]:.6g}")
        return line, title

    anim = FuncAnimation(fig, update, frames=len(data), interval=100, blit=False)

    mp4_path = "grav_gx_animation.mp4"
    gif_path = "grav_gx_animation.gif"
    saved = False

    # --- попытка сохранить в MP4 через ffmpeg ---
    try:
        anim.save(mp4_path, writer=FFMpegWriter(fps=10), dpi=120)
        print(f"Сохранено: {mp4_path}")
        saved = True
    except Exception as e:
        print(f"MP4 через ffmpeg не получился: {e}")
        print("Пробую GIF через Pillow...")

    # --- fallback: GIF ---
    if not saved:
        try:
            anim.save(gif_path, writer=PillowWriter(fps=10), dpi=120)
            print(f"Сохранено: {gif_path}")
            saved = True
        except Exception as e:
            print(f"GIF тоже не получился: {e}")

    if not saved:
        print("Не удалось сохранить анимацию.")
        sys.exit(1)

    plt.close(fig)


if __name__ == "__main__":
    # маску можно передать аргументом:  python script.py "path/to/grav_axis_center_*.csv"
    pattern = sys.argv[1] if len(sys.argv) > 1 else "grav_axis_center_*.csv"
    main(pattern)