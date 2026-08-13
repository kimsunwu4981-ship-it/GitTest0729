"""SKF 6205-2RS JEM (CWRU 드라이브엔드 베어링) 결함 특성 주파수 계산."""
import numpy as np


def bearing_fault_freqs(rpm, n=9, d=0.3126, D=1.537, phi=0.0):
    """SKF 6205 결함 특성 주파수 (Hz)

    Parameters
    ----------
    rpm : 축 회전수
    n   : 볼 수
    d   : 볼 지름 (inch)
    D   : 피치경 (inch)
    phi : 접촉각 (rad)
    """
    fr = rpm / 60.0                      # 축 회전 주파수
    ratio = (d / D) * np.cos(phi)
    bpfo = (n / 2) * fr * (1 - ratio)    # 외륜 결함
    bpfi = (n / 2) * fr * (1 + ratio)    # 내륜 결함
    bsf = (D / (2 * d)) * fr * (1 - ratio ** 2)  # 볼 결함 (스핀 주파수)
    ftf = (fr / 2) * (1 - ratio)         # 케이지
    return {"fr": fr, "BPFO": bpfo, "BPFI": bpfi, "BSF": bsf, "FTF": ftf}


if __name__ == "__main__":
    for rpm in (1797, 1772, 1750, 1730):
        f = bearing_fault_freqs(rpm)
        print(f"{rpm} rpm | " + " | ".join(f"{k}={v:7.2f} Hz" for k, v in f.items()))
