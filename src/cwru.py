"""CWRU .npz 데이터 로더 (srigas/CWRU_Bearing_NumPy 정리본)."""
from pathlib import Path
import numpy as np

DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "CWRU_Bearing_NumPy" / "Data"

# 파일명 규칙: {RPM}_{Fault}_{Diameter}_{End}.npz, 정상은 {RPM}_Normal.npz
# End: DE12(12kHz) / DE48(48kHz) / FE(12kHz). 정상 파일은 48kHz 수집.


def load_signal(name, rpm=1797, channel="DE"):
    """예: load_signal("IR_7_DE12") → (신호, fs)"""
    path = DATA_ROOT / f"{rpm} RPM" / f"{rpm}_{name}.npz"
    with np.load(path) as npz:
        sig = npz[channel].ravel()
    if name == "Normal":
        fs = 48000
    elif "DE48" in name:
        fs = 48000
    else:
        fs = 12000
    return sig, fs
