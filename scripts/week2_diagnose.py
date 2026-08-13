"""2주차: 엔벨로프 분석 기반 결함 자동 판정 + confusion matrix.

전체 RPM(1797/1772/1750/1730) × DE12 결함 파일 + 정상 파일을 판정한다.
실행:  .venv\\Scripts\\python.exe scripts\\week2_diagnose.py
출력:  outputs\\week2_envelope.png, outputs\\week2_confusion.png, 콘솔 판정 근거
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.bearing_freqs import bearing_fault_freqs
from src.cwru import load_signal
from src.envelope import classify, diagnose, envelope_spectrum

OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)

# ── 평가 대상: 4개 RPM × (정상 + IR/B 7·14·21·28 + OR@6 7·14·21) ──
RPMS = [1797, 1772, 1750, 1730]
CASES = []  # (rpm, 파일명, 정답 라벨)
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

print(f"{'파일':22s} {'정답':7s} {'판정':7s} {'BPFO비':>7s} {'BPFI비':>7s} {'BSF비':>7s}  근거")
print("-" * 100)
for rpm, name, truth in CASES:
    sig, fs = load_signal(name, rpm)
    diag = diagnose(sig, fs, rpm)
    pred = classify(diag)
    conf[LABELS.index(truth), LABELS.index(pred)] += 1
    ok = pred == truth
    n_correct += ok
    reasons = []
    for k, v in diag.items():
        if v["detected"]:
            reasons.append(f"{k} {v['peak_hz']:.1f}Hz 피크가 노이즈의 {v['peak_ratio']:.0f}배")
    reason = "; ".join(reasons) if reasons else "결함 주파수 피크 없음"
    mark = "" if ok else "  ← 오판정"
    print(f"{rpm}_{name:17s} {truth:7s} {pred:7s} "
          f"{diag['BPFO']['peak_ratio']:7.1f} {diag['BPFI']['peak_ratio']:7.1f} "
          f"{diag['BSF']['peak_ratio']:7.1f}  {reason}{mark}")

acc = n_correct / len(CASES)
print("-" * 100)
print(f"\n정확도: {n_correct}/{len(CASES)} = {acc:.1%}")
print("\nConfusion matrix (행=정답, 열=판정):")
print(f"{'':8s}" + "".join(f"{l:>8s}" for l in LABELS))
for i, l in enumerate(LABELS):
    print(f"{l:8s}" + "".join(f"{v:8d}" for v in conf[i]))

# ── confusion matrix 그림 ──
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.imshow(conf, cmap="Blues")
ax.set_xticks(range(4), LABELS)
ax.set_yticks(range(4), LABELS)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title(f"CWRU fault diagnosis — accuracy {acc:.1%} (n={len(CASES)})")
for i in range(4):
    for j in range(4):
        ax.text(j, i, conf[i, j], ha="center", va="center",
                color="white" if conf[i, j] > conf.max() / 2 else "black")
fig.tight_layout()
fig.savefig(OUT / "week2_confusion.png", dpi=150)

# ── 엔벨로프 스펙트럼 예시 그림 (1797rpm, 0.007") + 사이드밴드 확인 ──
freqs = bearing_fault_freqs(1797)
fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
demo = [("Normal", "Normal", None), ("IR_7_DE12", "Inner Race 0.007\"", "BPFI"),
        ("OR@6_7_DE12", "Outer Race 0.007\"", "BPFO"), ("B_7_DE12", "Ball 0.007\"", "BSF")]
for ax, (name, title, key) in zip(axes, demo):
    sig, fs = load_signal(name, 1797)
    f, E = envelope_spectrum(sig, fs)
    ax.plot(f, E, lw=0.7, color="#2b6cb0")
    ax.set_xlim(0, 350)
    ax.set_ylabel("Env. Amp")
    ax.set_title(f"{title} — envelope spectrum", fontsize=10)
    if key:
        for h in (1, 2, 3):
            ax.axvline(freqs[key] * h, color="crimson", ls="--", lw=0.9, alpha=0.8)
        if key == "BPFI":  # 내륜: BPFI 좌우 fr 간격 사이드밴드
            for sb in (-1, 1):
                ax.axvline(freqs["BPFI"] + sb * freqs["fr"], color="orange", ls=":", lw=1.0)
            ax.text(0.99, 0.88, "--- BPFI×1,2,3   ··· BPFI±fr sidebands",
                    transform=ax.transAxes, ha="right", fontsize=8, color="crimson")
        else:
            ax.text(0.99, 0.88, f"--- {key}×1,2,3",
                    transform=ax.transAxes, ha="right", fontsize=8, color="crimson")
axes[-1].set_xlabel("Frequency (Hz)")
fig.suptitle("Envelope Spectra @1797 rpm — fault frequencies now visible", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "week2_envelope.png", dpi=150)
print(f"\nsaved: {OUT / 'week2_confusion.png'}\nsaved: {OUT / 'week2_envelope.png'}")
