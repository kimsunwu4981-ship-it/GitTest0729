"""RUL(잔여수명) 예측 — 지수 열화 모델 피팅 (4주차 핵심 모듈)."""
import numpy as np
from scipy.optimize import curve_fit


def exp_model(t, a, b, c):
    return a * np.exp(b * t) + c


def predict_rul(rms_series, threshold, fit_window=40, gate_open=True):
    """최근 fit_window개 포인트로 지수 피팅 → 임계 도달 시점 외삽.

    rms_series : 현재까지 관측된 RMS 배열 (1분 간격)
    threshold  : 고장 판정 RMS
    gate_open  : kurtosis 급증 등으로 열화 시작이 확인된 뒤에만 True
                 (평탄 구간 피팅 발산 방지 — 가이드 '자주 막히는 지점 5')
    반환: 남은 분(min) 또는 None(예측 불가/열화 전)
    """
    if not gate_open:
        return None
    rms_series = np.asarray(rms_series, dtype=float)
    n = len(rms_series)
    if n < 8:
        return None
    w = min(fit_window, n)
    t = np.arange(n)
    t_fit, y_fit = t[-w:], rms_series[-w:]
    try:
        popt, _ = curve_fit(exp_model, t_fit - t_fit[0], y_fit,
                            p0=[0.1, 0.05, max(y_fit[0], 1e-6)], maxfev=5000)
        a, b, c = popt
        if b <= 0 or a <= 0:
            return None  # 증가 추세 아님
        if threshold <= c:
            return 0.0
        t_fail_local = np.log((threshold - c) / a) / b   # 윈도 시작 기준 시각
        rul = t_fail_local - (w - 1)                     # 현재(윈도 끝)로부터 남은 시간
        return float(max(0.0, rul))
    except RuntimeError:
        return None
