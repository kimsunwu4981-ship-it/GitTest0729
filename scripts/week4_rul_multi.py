"""4주차(확장): 여러 베어링에 대해 RUL 예측 + alpha-lambda 검증.

사용:  .venv\\Scripts\\python.exe scripts\\week4_rul_multi.py Bearing1_3
출력:  outputs\\week4_rul_<bearing>.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

from src.health import load_history
from src.rul import predict_rul

OUT = Path(__file__).resolve().parent.parent / "outputs"
bearing = sys.argv[1] if len(sys.argv) > 1 else "Bearing1_3"

cache = OUT / f"{bearing.lower()}_hi.csv"
if cache.exists():
    hi = pd.read_csv(cache).set_index("minute")
else:
    print(f"{bearing} 특징값 추출 중(스트리밍)...")
    hi = load_history("35Hz12kN", bearing)
    hi.to_csv(cache)

baseline_rms = hi["rms"].iloc[:20].mean()
threshold = 10 * baseline_rms
failure_min = int(hi.index[-1])

kurt_base = hi["kurtosis"].iloc[:20]
kurt_alarm = kurt_base.mean() + 5 * max(kurt_base.std(), 0.1)
gate_min = next((m for m in hi.index if hi.loc[m, "kurtosis"] > kurt_alarm), None)
# RMS 기반 보조 게이트: kurtosis가 안 튀는 완만 열화 대비
rms_gate = next((m for m in hi.index if hi.loc[m, "rms"] > 2 * baseline_rms), None)
gate_min = min(g for g in [gate_min, rms_gate] if g is not None) if (gate_min or rms_gate) else None
print(f"{bearing}: 수명 {failure_min}분, baseline RMS={baseline_rms:.3f}, "
      f"임계={threshold:.2f}, 게이트={gate_min}분")

rows = []
for now in hi.index:
    rul_pred = predict_rul(hi.loc[:now, "rms"].values, threshold, fit_window=40,
                           gate_open=(gate_min is not None and now >= gate_min))
    rows.append({"minute": now, "rul_pred": rul_pred, "rul_true": failure_min - now})
df = pd.DataFrame(rows).set_index("minute")
valid = df.dropna()

err_pct = (valid["rul_pred"] - valid["rul_true"]) / valid["rul_true"].clip(lower=1)
w30_all = (err_pct.abs() <= 0.3).mean()
# 열화 중반 이후 = 게이트 열림~사망 구간의 후반 50%
mid = gate_min + (failure_min - gate_min) // 2 if gate_min else failure_min
late = valid.loc[valid.index >= mid]
w30_late = ((late["rul_pred"] - late["rul_true"]).abs() / late["rul_true"].clip(lower=1) <= 0.3).mean() if len(late) else float("nan")
print(f"예측 시점 수: {len(valid)}, ±30% 이내(게이트 이후 전체): {w30_all:.1%}, "
      f"열화 중반({mid}분) 이후: {w30_late:.1%}")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(df.index, df["rul_true"], color="black", lw=1.5, label="실제 RUL")
ax.fill_between(df.index, df["rul_true"] * 0.7, df["rul_true"] * 1.3,
                color="gray", alpha=0.25, label="±30% 허용 대역")
ax.plot(valid.index, valid["rul_pred"], "o-", color="#e53e3e", ms=3, lw=1, label="예측 RUL")
if gate_min:
    ax.axvline(gate_min, color="#805ad5", ls="--", lw=1, label=f"게이트 열림 ({gate_min}분)")
ax.axvline(mid, color="#3182ce", ls=":", lw=1, label=f"열화 중반 ({mid}분)")
ax.set_xlabel("시간 (min)")
ax.set_ylabel("RUL (min)")
ax.set_title(f"{bearing} alpha-lambda — 중반 이후 ±30% 이내 {w30_late:.0%}")
ax.legend()
ax.set_ylim(0, max(failure_min - (gate_min or 0), 40) * 1.4)
fig.tight_layout()
fig.savefig(OUT / f"week4_rul_{bearing.lower()}.png", dpi=150)
print(f"saved: {OUT / f'week4_rul_{bearing.lower()}.png'}")
