"""Phyphox 실측 데이터를 서버 /ingest 로 전송 (7~8주차 대안 경로).

사용법:
  CSV 재생:   python scripts/phyphox_replay.py exported.csv
  실시간:     python scripts/phyphox_replay.py --remote http://<폰IP>:8080
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import requests

SERVER = "http://127.0.0.1:8000/ingest"


def send(sig, source):
    from src.health import health_features
    feat = health_features(np.asarray(sig, dtype=float))
    r = requests.post(SERVER, json={**feat, "source": source}, timeout=5)
    print(f"rms={feat['rms']:.4f} kurt={feat['kurtosis']:.2f} -> {r.status_code}")


def replay_csv(path):
    df = pd.read_csv(path)
    # Phyphox 컬럼 자동 탐색: 시간 + 절대가속도(또는 z축)
    tcol = next(c for c in df.columns if "time" in c.lower() or c.lower().startswith("t"))
    acol = next((c for c in df.columns if "absolute" in c.lower()), None)
    if acol is None:
        acol = next(c for c in df.columns if c.lower().strip().endswith("z") or "z (" in c.lower())
    t, a = df[tcol].values, df[acol].values
    fs = 1.0 / np.median(np.diff(t))
    n = int(fs)  # 1초 구간
    print(f"{path}: {len(a)} samples @ {fs:.0f}Hz -> {len(a)//n}초 재생")
    for i in range(0, len(a) - n, n):
        send(a[i:i + n], "phyphox-csv")
        time.sleep(1.0)


def stream_remote(base):
    url = f"{base.rstrip('/')}/get?accZ=full&acc_time=full"
    print(f"Phyphox 원격 스트리밍: {base} (Ctrl+C로 중단)")
    while True:
        try:
            r = requests.get(url, timeout=3).json()
            buf = [v[0] if isinstance(v, list) else v
                   for v in r["buffer"]["accZ"]["buffer"]]
            if len(buf) > 50:
                send(buf[-1024:], "phyphox-live")
        except Exception as e:
            print("수신 실패:", e)
        time.sleep(1.0)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--remote":
        stream_remote(sys.argv[2])
    elif len(sys.argv) >= 2:
        replay_csv(sys.argv[1])
    else:
        print(__doc__)
