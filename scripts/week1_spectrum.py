"""1주차: 정상 vs 결함(내륜/외륜/볼) 원시 FFT 스펙트럼 비교.

실행:  .venv\\Scripts\\python.exe scripts\\week1_spectrum.py
출력:  outputs\\week1_spectrum.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import rfft, rfftfreq

from src.bearing_freqs import bearing_fault_freqs
from src.cwru import load_signal

RPM = 1797
CASES = [
    ("Normal", "Normal (baseline)", None),
    ("IR_7_DE12", 'Inner Race fault 0.007"', "BPFI"),
    ("OR@6_7_DE12", 'Outer Race fault 0.007" @6:00', "BPFO"),
    ("B_7_DE12", 'Ball fault 0.007"', "BSF"),
]

freqs = bearing_fault_freqs(RPM)
print(f"[{RPM} rpm] 결함 특성 주파수:")
for k, v in freqs.items():
    print(f"  {k:5s} = {v:7.2f} Hz")

fig, axes = plt.subplots(len(CASES), 1, figsize=(12, 11), sharex=True)
for ax, (name, title, fault_key) in zip(axes, CASES):
    sig, fs = load_signal(name, RPM)
    X = np.abs(rfft(sig)) / len(sig)
    f = rfftfreq(len(sig), 1 / fs)
    ax.plot(f, X, lw=0.6, color="#2b6cb0")
    ax.set_xlim(0, 500)
    ax.set_ylabel("Amp")
    ax.set_title(f"{title}  (fs={fs//1000}kHz, N={len(sig):,})", fontsize=10)
    # 결함 특성 주파수 및 고조파 표시
    if fault_key:
        for h in (1, 2, 3):
            ax.axvline(freqs[fault_key] * h, color="crimson", ls="--", lw=0.8, alpha=0.7)
        ax.axvline(freqs["fr"], color="green", ls=":", lw=0.8)
        ax.text(0.99, 0.9, f"--- {fault_key}×1,2,3   ··· fr",
                transform=ax.transAxes, ha="right", fontsize=8, color="crimson")

axes[-1].set_xlabel("Frequency (Hz)")
fig.suptitle(f"CWRU Raw Spectra @ {RPM} rpm — Normal vs Faults", fontsize=13)
fig.tight_layout()
out = Path(__file__).resolve().parent.parent / "outputs" / "week1_spectrum.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=150)
print(f"saved: {out}")

# 각 케이스 기본 통계 출력 (정상 대비 결함의 에너지 차이 확인)
print("\n케이스별 RMS:")
for name, title, _ in CASES:
    sig, fs = load_signal(name, RPM)
    rms = np.sqrt(np.mean(sig ** 2))
    print(f"  {title:35s} RMS = {rms:.4f}")
