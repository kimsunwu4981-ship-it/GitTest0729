"""3주차: Bearing1_1 전체 수명 열화 곡선 + 3단계 상태 전이 자동 검출.

실행:  .venv\\Scripts\\python.exe scripts\\week3_degradation.py
출력:  outputs\\week3_degradation.png, outputs\\bearing1_1_hi.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

from src.health import (STATE_CRITICAL, STATE_DEGRADING, STATE_NORMAL,
                        classify_state, load_history, make_baseline)

OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)

print("Bearing1_1 (35Hz/12kN, 외륜 결함으로 사망) 스트리밍 로드 중...")
hi = load_history("35Hz12kN", "Bearing1_1")
hi.to_csv(OUT / "bearing1_1_hi.csv")
print(f"스냅숏 {len(hi)}개 (= {len(hi)}분 수명)")

baseline = make_baseline(hi)
print(f"baseline RMS={baseline['rms']:.4f}, kurtosis={baseline['kurtosis']:.2f}")

states = [classify_state(row, baseline) for _, row in hi.iterrows()]
hi["state"] = states

# 상태 전이 시점 검출 (최초로 해당 상태에 진입한 분)
first_degrade = next((m for m, s in zip(hi.index, states) if s != STATE_NORMAL), None)
first_critical = next((m for m, s in zip(hi.index, states) if s == STATE_CRITICAL), None)
print(f"열화 진행 진입: {first_degrade}분  /  위험 진입: {first_critical}분  /  총 수명: {hi.index[-1]}분")

# kurtosis 조기 경보 시점 (baseline + 5σ 초과 최초 시점)
kurt_alarm = baseline["kurtosis"] + 5 * max(baseline["kurtosis_std"], 0.1)
first_kurt = next((m for m in hi.index if hi.loc[m, "kurtosis"] > kurt_alarm), None)
print(f"kurtosis 조기 경보(>{kurt_alarm:.1f}): {first_kurt}분")

# ── 그림: RMS / kurtosis / 상태 밴드 ──
COLORS = {STATE_NORMAL: "#38a169", STATE_DEGRADING: "#d69e2e", STATE_CRITICAL: "#e53e3e"}
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True,
                         gridspec_kw={"height_ratios": [3, 3, 0.8]})

axes[0].plot(hi.index, hi["rms"], color="#2b6cb0", lw=1.2)
axes[0].axhline(baseline["rms"] * 2, color="#d69e2e", ls="--", lw=1, label="2×baseline (열화)")
axes[0].axhline(baseline["rms"] * 10, color="#e53e3e", ls="--", lw=1, label="10×baseline (위험)")
axes[0].set_ylabel("RMS")
axes[0].set_yscale("log")
axes[0].legend(fontsize=8)
axes[0].set_title("Bearing1_1 run-to-failure — RMS (degradation progress)")

axes[1].plot(hi.index, hi["kurtosis"], color="#805ad5", lw=1.2)
axes[1].axhline(kurt_alarm, color="crimson", ls="--", lw=1, label=f"early alarm ({kurt_alarm:.1f})")
axes[1].set_ylabel("Kurtosis")
axes[1].legend(fontsize=8)
axes[1].set_title("Kurtosis (early warning)")

for m, s in zip(hi.index, states):
    axes[2].axvspan(m - 0.5, m + 0.5, color=COLORS[s])
axes[2].set_yticks([])
axes[2].set_xlabel("Time (min)")
axes[2].set_title("state: green=normal / yellow=degrading / red=critical", fontsize=9)

for ax in axes[:2]:
    if first_degrade:
        ax.axvline(first_degrade, color="#d69e2e", lw=1, alpha=0.6)
    if first_critical:
        ax.axvline(first_critical, color="#e53e3e", lw=1, alpha=0.6)

fig.tight_layout()
fig.savefig(OUT / "week3_degradation.png", dpi=150)
print(f"saved: {OUT / 'week3_degradation.png'}")
