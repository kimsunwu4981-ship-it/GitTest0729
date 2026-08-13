"""건전성 지표(Health Index) 및 열화 단계 판정 (3주차 핵심 모듈)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

XJTU_ROOT = Path(__file__).resolve().parent.parent / "data" / "XJTU-SY"


def health_features(sig):
    """1개 스냅숏(1.28초) 신호 → 시간영역 건전성 지표."""
    rms = float(np.sqrt(np.mean(sig ** 2)))
    peak = float(np.max(np.abs(sig)))
    return {
        "rms": rms,
        "kurtosis": float(kurtosis(sig)),
        "peak": peak,
        "crest": peak / rms if rms > 0 else 0.0,
    }


def bearing_files(condition="35Hz12kN", bearing="Bearing1_1"):
    """스냅숏 CSV를 번호순으로 정렬해 반환 (1.csv = 새 베어링)."""
    folder = XJTU_ROOT / condition / bearing
    return sorted(folder.glob("*.csv"), key=lambda p: int(p.stem))


def load_history(condition="35Hz12kN", bearing="Bearing1_1", channel="Horizontal_vibration_signals"):
    """폴더 전체를 스트리밍으로 읽어 특징값 시계열 DataFrame 생성.

    CSV를 한 파일씩 읽고 즉시 버려 메모리 사용을 최소화한다 (16GB RAM 대응).
    """
    rows = []
    for fp in bearing_files(condition, bearing):
        sig = pd.read_csv(fp)[channel].values
        feat = health_features(sig)
        feat["minute"] = int(fp.stem)
        rows.append(feat)
    return pd.DataFrame(rows).set_index("minute").sort_index()


# ── 열화 3단계 판정 ──────────────────────────────────────────────
STATE_NORMAL, STATE_DEGRADING, STATE_CRITICAL = "normal", "degrading", "critical"


def make_baseline(hi, n_baseline=20):
    """초기 n개 스냅숏 평균으로 기준선 산출."""
    base = hi.iloc[:n_baseline]
    return {"rms": base["rms"].mean(), "kurtosis": base["kurtosis"].mean(),
            "kurtosis_std": base["kurtosis"].std()}


def classify_state(feat, baseline, rms_degrade=2.0, rms_critical=10.0, kurt_critical=15.0):
    """가이드 3-4의 임계값 규칙.

    - 정상: RMS < 2×baseline
    - 열화 진행: 2× ≤ RMS < 10× → 점검 계획 수립
    - 위험: RMS ≥ 10× 또는 kurtosis 급증 → 즉시 정지 검토
    """
    ratio = feat["rms"] / baseline["rms"]
    if ratio >= rms_critical or feat["kurtosis"] >= kurt_critical:
        return STATE_CRITICAL
    if ratio >= rms_degrade:
        return STATE_DEGRADING
    return STATE_NORMAL
