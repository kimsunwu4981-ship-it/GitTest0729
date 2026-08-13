"""Blender 애니메이션 동기화 엔벨로프 해석 창.

Blender의 BearingTwin 씬이 재생/스크럽될 때마다 현재 프레임을
%TEMP%\\bearing_twin_frame.txt 로 내보내고(프레임 핸들러),
이 창이 그 프레임에 해당하는 Bearing1_1의 분(minute) 데이터를
실시간으로 엔벨로프 해석해 표시한다.  (2프레임 = 1분, 1~123분)

실행:  .venv\\Scripts\\python.exe scripts\\analysis_window_live.py
"""
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

from src.envelope import envelope_spectrum
from src.health import health_features

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "XJTU-SY" / "35Hz12kN" / "Bearing1_1"
FRAME_FILE = Path(tempfile.gettempdir()) / "bearing_twin_frame.txt"
FS = 25600
TOTAL_MIN = 123
BPFO = 107.9  # LDK UER204 @35Hz

hi = pd.read_csv(ROOT / "outputs" / "bearing1_1_hi.csv").set_index("minute")
BASE_RMS = hi["rms"].iloc[:20].mean()

STATE_COLOR = {"정상": "#0ca30c", "열화 진행": "#c98500", "위험": "#d03b3b"}


@lru_cache(maxsize=32)
def envelope_of(minute):
    sig = pd.read_csv(DATA / f"{minute}.csv")["Horizontal_vibration_signals"].values
    f, E = envelope_spectrum(sig, FS)
    keep = f <= 400
    return f[keep], E[keep], health_features(sig)


def current_minute():
    try:
        frame = int(FRAME_FILE.read_text().strip())
    except (OSError, ValueError):
        frame = 1
    return int(np.clip(round(frame / 2), 1, TOTAL_MIN)), frame


# ── figure 구성: 좌측 엔벨로프, 우측 RMS 추이 + 현재 위치 ──
fig, (ax_env, ax_rms) = plt.subplots(1, 2, figsize=(14, 5.5),
                                     gridspec_kw={"width_ratios": [1.6, 1]})
fig.canvas.manager.set_window_title("Blender 연동 엔벨로프 해석 — Bearing1_1")

line_env, = ax_env.plot([], [], lw=0.9, color="#2a78d6")
for h in (1, 2, 3):
    ax_env.axvline(BPFO * h, color="crimson", ls="--", lw=1, alpha=0.8)
ax_env.set_xlim(0, 400)
ax_env.set_xlabel("주파수 (Hz)")
ax_env.set_ylabel("엔벨로프 진폭")
title_env = ax_env.set_title("")
info_txt = ax_env.text(0.99, 0.95, "", transform=ax_env.transAxes,
                       ha="right", va="top", fontsize=11)
ax_env.text(BPFO, 0, " BPFO×1,2,3", color="crimson", fontsize=9)

ax_rms.plot(hi.index, hi["rms"], lw=1.2, color="#2a78d6")
ax_rms.axhline(2 * BASE_RMS, color="#c98500", ls="--", lw=0.9)
ax_rms.axhline(10 * BASE_RMS, color="#d03b3b", ls="--", lw=0.9)
ax_rms.set_yscale("log")
ax_rms.set_xlabel("시간 (분)")
ax_rms.set_ylabel("RMS")
ax_rms.set_title("전체 수명 RMS — 세로선 = 현재 애니메이션 위치")
cursor = ax_rms.axvline(1, color="#0b0b0b", lw=1.5)

_last = [None]


def update(_):
    minute, frame = current_minute()
    if minute == _last[0]:
        return []
    _last[0] = minute
    f, E, feat = envelope_of(minute)
    line_env.set_data(f, E)
    ax_env.set_ylim(0, max(E.max() * 1.15, 1e-4))
    ratio = feat["rms"] / BASE_RMS
    state = "위험" if ratio >= 10 else ("열화 진행" if ratio >= 2 else "정상")
    title_env.set_text(f"엔벨로프 스펙트럼 — {minute}분 (frame {frame})")
    info_txt.set_text(f"RMS {feat['rms']:.2f} ({ratio:.1f}×)   "
                      f"kurtosis {feat['kurtosis']:.1f}   [{state}]")
    info_txt.set_color(STATE_COLOR[state])
    cursor.set_xdata([minute, minute])
    cursor.set_color(STATE_COLOR[state])
    fig.canvas.draw_idle()
    print(f"minute={minute} frame={frame} state={state}", flush=True)
    return []


ani = FuncAnimation(fig, update, interval=250, cache_frame_data=False)
fig.tight_layout()
plt.show()
