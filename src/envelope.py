"""엔벨로프(포락선) 분석 및 결함 자동 판정 (2주차 핵심 모듈)."""
import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import kurtosis as _kurtosis

from src.bearing_freqs import bearing_fault_freqs


def envelope_spectrum(sig, fs, band=(2000, 5500)):
    """대역통과 → 힐베르트 포락선 → FFT."""
    b, a = butter(4, [band[0] / (fs / 2), band[1] / (fs / 2)], btype="band")
    filtered = filtfilt(b, a, sig)
    env = np.abs(hilbert(filtered))
    env = env - env.mean()
    E = np.abs(rfft(env)) / len(env)
    f = rfftfreq(len(env), 1 / fs)
    return f, E


def diagnose(sig, fs, rpm, tol_pct=0.02, snr_threshold=5.0, band=(2000, 5500)):
    """엔벨로프 스펙트럼에서 결함 주파수 피크 유무로 자동 판정.

    tol_pct: 이론값 대비 허용 오차 (미끄럼 보정, ±2%)
    반환: {"BPFO": {"target_hz", "peak_hz", "peak_ratio", "detected"}, ...}
    """
    f, E = envelope_spectrum(sig, fs, band)
    freqs = bearing_fault_freqs(rpm)
    noise_floor = np.median(E[(f > 20) & (f < 500)])
    # 볼 결함은 볼이 1회전에 내·외륜을 각각 한 번씩 때려 2×BSF가 우세한 경우가 많음
    harmonics = {"BPFO": (1,), "BPFI": (1,), "BSF": (1, 2)}
    result = {}
    for name in ["BPFO", "BPFI", "BSF"]:
        best_peak, best_hz = 0.0, np.nan
        for h in harmonics[name]:
            target = freqs[name] * h
            tol = max(3.0, target * tol_pct)
            mask = (f > target - tol) & (f < target + tol)
            if mask.any():
                idx = np.argmax(E[mask])
                if E[mask][idx] > best_peak:
                    best_peak = E[mask][idx]
                    best_hz = f[mask][idx]
        ratio = best_peak / noise_floor if noise_floor > 0 else 0.0
        result[name] = {
            "target_hz": freqs[name],
            "peak_hz": best_hz,
            "peak_ratio": ratio,
            "detected": ratio > snr_threshold,
        }
    return result


def classify(diag):
    """진단 결과 → 단일 라벨. 피크비가 가장 큰 detected 결함, 없으면 Normal."""
    detected = {k: v["peak_ratio"] for k, v in diag.items() if v["detected"]}
    if not detected:
        return "Normal"
    return max(detected, key=detected.get)


# ────────────────────────────────────────────────────────────────────
# 개선판: 첨도 기반 자동 대역 선택(간이 커토그램) + 고조파 합산 스코어
# ────────────────────────────────────────────────────────────────────

def select_band(sig, fs):
    """후보 대역 중 대역통과 신호의 첨도가 최대인 대역 선택.

    결함 충격은 임펄스성 → 공진대역을 제대로 잡으면 첨도가 커진다.
    (커토그램의 간이 버전, Antoni 2006)
    """
    nyq = fs / 2
    candidates = [(500, 1500), (1000, 2500), (1500, 3500), (2000, 4000),
                  (2500, 4500), (2000, 5500), (3000, 5500), (3500, 5800)]
    best_band, best_k = (2000, 5500), -np.inf
    for lo, hi in candidates:
        if hi >= nyq:
            continue
        b, a = butter(4, [lo / nyq, hi / nyq], btype="band")
        filtered = filtfilt(b, a, sig)
        k = _kurtosis(filtered)
        if k > best_k:
            best_k, best_band = k, (lo, hi)
    return best_band, best_k


def _peak_snr(f, E, target, noise_floor, tol_pct=0.02):
    """target ± tol 안의 최대 피크 / 노이즈 플로어."""
    tol = max(2.0, target * tol_pct)
    mask = (f > target - tol) & (f < target + tol)
    if not mask.any() or noise_floor <= 0:
        return 0.0, np.nan
    idx = np.argmax(E[mask])
    return E[mask][idx] / noise_floor, f[mask][idx]


def diagnose_v2(sig, fs, rpm, detect_threshold=15.0):
    """고조파 합산 + 사이드밴드 증거 기반 판정.

    score(결함) = Σ 고조파 SNR (+ BPFI는 fr 사이드밴드, BSF는 FTF 사이드밴드 가산)
    반환: (scores dict, band, 판정 라벨)
    """
    band, _ = select_band(sig, fs)
    f, E = envelope_spectrum(sig, fs, band)
    freqs = bearing_fault_freqs(rpm)
    noise_floor = np.median(E[(f > 20) & (f < 500)])

    detail = {}
    for name, sb_freq in [("BPFO", None), ("BPFI", freqs["fr"]), ("BSF", freqs["FTF"])]:
        base = freqs[name]
        # BSF는 2×BSF(볼 1회전당 내·외륜 타격 2회)가 우세 → 짝수 고조파 사용
        harm_targets = [2 * base, 4 * base] if name == "BSF" else [base, 2 * base, 3 * base]
        snrs, hzs = [], []
        for t in harm_targets:
            s, hz = _peak_snr(f, E, t, noise_floor)
            snrs.append(s)
            hzs.append(hz)
        score = float(np.sum(snrs))
        # 사이드밴드 증거: 1차 고조파 좌우 변조 주파수 간격 피크
        sb_score = 0.0
        if sb_freq is not None:
            for sgn in (-1, 1):
                s, _ = _peak_snr(f, E, harm_targets[0] + sgn * sb_freq, noise_floor)
                sb_score += s
            score += 0.5 * sb_score
        detail[name] = {"score": score, "harmonic_snrs": snrs,
                        "harmonic_hz": hzs, "sideband_snr": sb_score}

    scores = {k: v["score"] for k, v in detail.items()}
    label = max(scores, key=scores.get)
    if scores[label] < detect_threshold:
        label = "Normal"
    return detail, band, label
