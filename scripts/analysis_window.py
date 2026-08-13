"""FFT + 엔벨로프 해석 결과를 GUI 창으로 표시.

실행:  .venv\\Scripts\\python.exe scripts\\analysis_window.py
(창을 닫을 때까지 프로세스가 유지된다)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

from src.bearing_freqs import bearing_fault_freqs
from src.cwru import load_signal
from src.envelope import envelope_spectrum

ROOT = Path(__file__).resolve().parent.parent

# ── 데이터 준비 ──────────────────────────────────────────────
sig, fs = load_signal("IR_7_DE12", 1797)          # CWRU 내륜 결함
freqs = bearing_fault_freqs(1797)

xjtu_fp = ROOT / "data" / "XJTU-SY" / "35Hz12kN" / "Bearing1_1" / "120.csv"
xjtu_sig = pd.read_csv(xjtu_fp)["Horizontal_vibration_signals"].values
XJTU_FS = 25600
xf = {"BPFO": 107.9, "BPFI": 172.1}               # LDK UER204 @35Hz

fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
fig.canvas.manager.set_window_title("베어링 FFT / 엔벨로프 해석")

# (1) 시간 파형
ax = axes[0][0]
t = np.arange(int(fs * 0.2)) / fs
ax.plot(t, sig[: len(t)], lw=0.5, color="#2a78d6")
ax.set_title("CWRU 내륜 결함 0.007\" — 시간 파형 (0.2초)")
ax.set_xlabel("시간 (s)")
ax.set_ylabel("가속도")

# (2) 원시 FFT
ax = axes[0][1]
X = np.abs(rfft(sig)) / len(sig)
f = rfftfreq(len(sig), 1 / fs)
ax.plot(f, X, lw=0.6, color="#2a78d6")
ax.set_xlim(0, 500)
ax.axvline(freqs["BPFI"], color="crimson", ls="--", lw=1, label=f"BPFI {freqs['BPFI']:.0f}Hz")
ax.set_title("원시 FFT — 결함 주파수가 잘 안 보임")
ax.set_xlabel("주파수 (Hz)")
ax.legend(fontsize=9)

# (3) 엔벨로프 스펙트럼 (CWRU)
ax = axes[1][0]
fe, E = envelope_spectrum(sig, fs)
ax.plot(fe, E, lw=0.8, color="#2a78d6")
ax.set_xlim(0, 360)
for h in (1, 2):
    ax.axvline(freqs["BPFI"] * h, color="crimson", ls="--", lw=1,
               label=f"BPFI×{h}" if h == 1 else None)
for sb in (-1, 1):
    ax.axvline(freqs["BPFI"] + sb * freqs["fr"], color="orange", ls=":", lw=1,
               label="BPFI±fr 사이드밴드" if sb == -1 else None)
ax.set_title("엔벨로프 스펙트럼 — BPFI와 사이드밴드가 선명")
ax.set_xlabel("주파수 (Hz)")
ax.legend(fontsize=9)

# (4) XJTU 말기 엔벨로프
ax = axes[1][1]
fe2, E2 = envelope_spectrum(xjtu_sig, XJTU_FS)
ax.plot(fe2, E2, lw=0.8, color="#2a78d6")
ax.set_xlim(0, 400)
for h in (1, 2, 3):
    ax.axvline(xf["BPFO"] * h, color="crimson", ls="--", lw=1,
               label="BPFO×1,2,3" if h == 1 else None)
ax.set_title("XJTU Bearing1_1 사망 3분 전 (120분) — BPFO 고조파")
ax.set_xlabel("주파수 (Hz)")
ax.legend(fontsize=9)

fig.tight_layout()
out = ROOT / "outputs" / "analysis_window.png"
fig.savefig(out, dpi=130)
print(f"saved: {out}")
plt.show()
