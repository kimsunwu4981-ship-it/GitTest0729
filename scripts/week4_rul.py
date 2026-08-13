"""4주차: 매 시점 RUL 예측 반복 → alpha-lambda 검증 그래프.

실행:  .venv\\Scripts\\python.exe scripts\\week4_rul.py
출력:  outputs\\week4_rul.png, 콘솔 오차 통계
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

from src.rul import predict_rul

OUT = Path(__file__).resolve().parent.parent / "outputs"
hi = pd.read_csv(OUT / "bearing1_1_hi.csv").set_index("minute")

baseline_rms = hi["rms"].iloc[:20].mean()
threshold = 10 * baseline_rms          # 위험(고장) 판정선 = 3주차 critical 기준
failure_min = int(hi.index[-1])        # 실제 사망 시점 (123분)

# 게이트: kurtosis 조기 경보(3주차) 이후에만 RUL 계산
kurt_base = hi["kurtosis"].iloc[:20]
kurt_alarm = kurt_base.mean() + 5 * max(kurt_base.std(), 0.1)
gate_min = next((m for m in hi.index if hi.loc[m, "kurtosis"] > kurt_alarm), None)
print(f"게이트 열림(kurtosis 경보): {gate_min}분, 고장 임계 RMS={threshold:.2f}, 실제 사망: {failure_min}분")

rows = []
for now in hi.index:
    rms_hist = hi.loc[:now, "rms"].values
    rul_pred = predict_rul(rms_hist, threshold, fit_window=40, gate_open=(gate_min is not None and now >= gate_min))
    rul_true = failure_min - now
    rows.append({"minute": now, "rul_pred": rul_pred, "rul_true": rul_true})
df = pd.DataFrame(rows).set_index("minute")
valid = df.dropna()
print(f"예측 산출 시점 수: {len(valid)} (게이트 이후 {failure_min - gate_min + 1}분 중)")

# 오차 통계 (열화 중반 이후 = 게이트 이후 구간)
err_pct = ((valid["rul_pred"] - valid["rul_true"]) / valid["rul_true"].clip(lower=1) * 100)
within30 = (err_pct.abs() <= 30).mean()
print(f"±30% 이내 비율: {within30:.1%}")
print(f"중앙값 절대 오차: {abs(valid['rul_pred'] - valid['rul_true']).median():.1f}분")
for m in valid.index[::5]:
    print(f"  {m:3d}분 시점: 예측 RUL {valid.loc[m,'rul_pred']:6.1f}분 vs 실제 {valid.loc[m,'rul_true']:3d}분")

# ── alpha-lambda plot ──
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(df.index, df["rul_true"], color="black", lw=1.5, label="실제 RUL")
ax.fill_between(df.index, df["rul_true"] * 0.7, df["rul_true"] * 1.3,
                color="gray", alpha=0.25, label="±30% 허용 대역")
ax.plot(valid.index, valid["rul_pred"], "o-", color="#e53e3e", ms=4, lw=1, label="예측 RUL")
if gate_min:
    ax.axvline(gate_min, color="#805ad5", ls="--", lw=1, label=f"게이트 열림 ({gate_min}분)")
ax.set_xlabel("시간 (min)")
ax.set_ylabel("RUL (min)")
ax.set_title(f"Bearing1_1 alpha-lambda plot — ±30% 이내 {within30:.0%}")
ax.legend()
ax.set_ylim(0, 60)
fig.tight_layout()
fig.savefig(OUT / "week4_rul.png", dpi=150)
print(f"saved: {OUT / 'week4_rul.png'}")
