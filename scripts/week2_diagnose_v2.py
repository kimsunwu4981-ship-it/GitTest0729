"""2주차 개선판: 첨도 기반 대역 자동 선택 + 고조파 합산 스코어 판정."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.cwru import load_signal
from src.envelope import diagnose_v2

OUT = Path(__file__).resolve().parent.parent / "outputs"

RPMS = [1797, 1772, 1750, 1730]
CASES = []
for rpm in RPMS:
    CASES.append((rpm, "Normal", "Normal"))
    for d in (7, 14, 21, 28):
        CASES.append((rpm, f"IR_{d}_DE12", "BPFI"))
        CASES.append((rpm, f"B_{d}_DE12", "BSF"))
    for d in (7, 14, 21):
        CASES.append((rpm, f"OR@6_{d}_DE12", "BPFO"))

LABELS = ["Normal", "BPFO", "BPFI", "BSF"]
conf = np.zeros((4, 4), dtype=int)
n_correct = 0
rows = []

print(f"{'파일':22s} {'정답':7s} {'판정':7s} {'대역':>10s} {'BPFO점수':>9s} {'BPFI점수':>9s} {'BSF점수':>9s}")
print("-" * 90)
for rpm, name, truth in CASES:
    sig, fs = load_signal(name, rpm)
    detail, band, pred = diagnose_v2(sig, fs, rpm)
    conf[LABELS.index(truth), LABELS.index(pred)] += 1
    ok = pred == truth
    n_correct += ok
    mark = "" if ok else "  ← 오판정"
    print(f"{rpm}_{name:17s} {truth:7s} {pred:7s} {band[0]}-{band[1]:>5d} "
          f"{detail['BPFO']['score']:9.1f} {detail['BPFI']['score']:9.1f} "
          f"{detail['BSF']['score']:9.1f}{mark}")

acc = n_correct / len(CASES)
print("-" * 90)
print(f"\n정확도(전체 48파일, 28mil 포함): {n_correct}/{len(CASES)} = {acc:.1%}")

# 가이드 범위(0.007~0.021", 심각 결함 28mil 제외) 정확도도 별도 산출
core = [(r, n, t) for r, n, t in CASES if "_28_" not in n]
n_core_ok = 0
for rpm, name, truth in core:
    sig, fs = load_signal(name, rpm)
    _, _, pred = diagnose_v2(sig, fs, rpm)
    n_core_ok += pred == truth
print(f"정확도(7~21mil, {len(core)}파일): {n_core_ok}/{len(core)} = {n_core_ok/len(core):.1%}")

print("\nConfusion matrix (행=정답, 열=판정) — 전체 48파일:")
print(f"{'':8s}" + "".join(f"{l:>8s}" for l in LABELS))
for i, l in enumerate(LABELS):
    print(f"{l:8s}" + "".join(f"{v:8d}" for v in conf[i]))

fig, ax = plt.subplots(figsize=(5.5, 5))
ax.imshow(conf, cmap="Blues")
ax.set_xticks(range(4), LABELS)
ax.set_yticks(range(4), LABELS)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title(f"v2 (auto-band + harmonic sum) — acc {acc:.1%}")
for i in range(4):
    for j in range(4):
        ax.text(j, i, conf[i, j], ha="center", va="center",
                color="white" if conf[i, j] > conf.max() / 2 else "black")
fig.tight_layout()
fig.savefig(OUT / "week2_confusion_v2.png", dpi=150)
print(f"\nsaved: {OUT / 'week2_confusion_v2.png'}")
