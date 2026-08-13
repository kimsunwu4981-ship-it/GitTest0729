"""디지털 트윈 대시보드 서버 (5~6주차).

XJTU-SY 스냅숏 CSV를 1초=1분으로 압축 재생하며 WebSocket으로
특징값·엔벨로프 스펙트럼·상태·RUL을 push한다.

실행:  .venv\\Scripts\\python.exe -m uvicorn server:app --port 8000
접속:  http://127.0.0.1:8000
"""
import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.envelope import envelope_spectrum
from src.health import (bearing_files, classify_state, health_features,
                        make_baseline)
from src.rul import predict_rul

ROOT = Path(__file__).resolve().parent
FS = 25600  # XJTU-SY 샘플링

# LDK UER204 결함 특성 주파수 (35Hz 축 기준) — XJTU-SY 논문 제원
#  볼 8개, 볼지름 7.92mm, 피치경 34.55mm
def xjtu_fault_freqs(shaft_hz=35.0, n=8, d=7.92, D=34.55):
    ratio = d / D
    return {
        "fr": shaft_hz,
        "BPFO": (n / 2) * shaft_hz * (1 - ratio),
        "BPFI": (n / 2) * shaft_hz * (1 + ratio),
        "BSF": (D / (2 * d)) * shaft_hz * (1 - ratio ** 2),
        "FTF": (shaft_hz / 2) * (1 - ratio),
    }


app = FastAPI(title="Bearing Digital Twin")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

DEFAULT_BEARING = "Bearing1_1"

# ── 실물 채널 (7~8주차): ESP32/Phyphox 등 외부 센서 수신 ──────────
import time as _time

from pydantic import BaseModel


class LiveSample(BaseModel):
    """외부 장치가 POST하는 측정값.

    두 가지 형태 지원:
      1) 특징값 직접 전송: rms/kurtosis/peak/crest  (ESP32에서 계산)
      2) 원시 샘플 전송: samples + fs               (Phyphox 내보내기 등)
    """
    rms: float | None = None
    kurtosis: float | None = None
    peak: float | None = None
    crest: float | None = None
    samples: list[float] | None = None
    fs: float | None = None
    source: str = "esp32"


LIVE = {"history": [], "latest": None, "baseline_rms": None}


@app.post("/ingest")
async def ingest(s: LiveSample):
    if s.samples:
        feat = health_features(np.asarray(s.samples, dtype=float))
    else:
        feat = {"rms": s.rms or 0.0, "kurtosis": s.kurtosis or 0.0,
                "peak": s.peak or 0.0, "crest": s.crest or 0.0}
    entry = {"t": _time.time(), "source": s.source,
             **{k: round(float(v), 4) for k, v in feat.items()}}
    LIVE["latest"] = entry
    LIVE["history"].append(entry)
    LIVE["history"] = LIVE["history"][-600:]
    # 처음 20개 평균을 기준선으로
    if LIVE["baseline_rms"] is None and len(LIVE["history"]) >= 20:
        LIVE["baseline_rms"] = round(
            float(np.mean([h["rms"] for h in LIVE["history"][:20]])), 4)
    return {"ok": True, "n": len(LIVE["history"])}


@app.get("/live")
async def live():
    return LIVE


@app.get("/")
async def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.websocket("/ws")
async def stream(ws: WebSocket):
    await ws.accept()
    params = ws.query_params if hasattr(ws, "query_params") else {}
    bearing = params.get("bearing", DEFAULT_BEARING) if params else DEFAULT_BEARING
    try:
        start_at = max(1, int(params.get("start", "1")))
    except (TypeError, ValueError):
        start_at = 1
    files = bearing_files("35Hz12kN", bearing)
    if not files:
        await ws.close()
        return

    freqs = xjtu_fault_freqs(35.0)
    baseline = None
    kurt_alarm = None
    gate_open = False
    rms_hist = []
    hist_payload = []  # 대시보드 추이 차트용 누적 (rms, kurtosis)

    try:
        for i, fp in enumerate(files):
            df = pd.read_csv(fp)
            sig = df["Horizontal_vibration_signals"].values
            feat = health_features(sig)
            rms_hist.append(feat["rms"])
            fast_forward = (i + 1) < start_at  # start 이전 구간은 상태만 누적, 전송 생략

            if i == 19:  # 초기 20개로 기준선 확정
                hi20 = pd.DataFrame([health_features(
                    pd.read_csv(f)["Horizontal_vibration_signals"].values) for f in files[:20]])
                baseline = {"rms": hi20["rms"].mean(), "kurtosis": hi20["kurtosis"].mean(),
                            "kurtosis_std": hi20["kurtosis"].std()}
                kurt_alarm = baseline["kurtosis"] + 5 * max(baseline["kurtosis_std"], 0.1)

            if baseline is None:
                state = "normal"
                rul = None
            else:
                state = classify_state(feat, baseline)
                if not gate_open and (feat["kurtosis"] > kurt_alarm or feat["rms"] > 2 * baseline["rms"]):
                    gate_open = True
                rul = predict_rul(np.array(rms_hist), 10 * baseline["rms"],
                                  fit_window=40, gate_open=gate_open)

            hist_payload.append({"minute": i + 1, "rms": round(feat["rms"], 4),
                                 "kurtosis": round(feat["kurtosis"], 3)})
            if fast_forward:
                continue

            f, E = envelope_spectrum(sig, FS)
            keep = f <= 400
            # 400Hz까지 1600포인트 내외로 다운샘플
            fk, Ek = f[keep], E[keep]
            step = max(1, len(fk) // 1200)

            noise = float(np.median(E[(f > 20) & (f < 500)]))
            bpfo_mask = (f > freqs["BPFO"] * 0.97) & (f < freqs["BPFO"] * 1.03)
            bpfo_ratio = float(E[bpfo_mask].max() / noise) if noise > 0 and bpfo_mask.any() else 0.0

            payload = {
                "bearing": bearing,
                "minute": i + 1,
                "total_minutes": len(files),
                "features": {k: round(v, 4) for k, v in feat.items()},
                "baseline_rms": round(baseline["rms"], 4) if baseline else None,
                "state": state,
                "gate_open": gate_open,
                "rul_min": round(rul, 1) if rul is not None else None,
                "bpfo_ratio": round(bpfo_ratio, 1),
                "fault_freqs": {k: round(v, 1) for k, v in freqs.items()},
                "spectrum": {"f": np.round(fk[::step], 2).tolist(),
                             "E": np.round(Ek[::step], 6).tolist()},
                "history": hist_payload[-600:],
            }
            await ws.send_text(json.dumps(payload))
            await asyncio.sleep(1.0)  # 1분 데이터 → 1초 재생
        await ws.send_text(json.dumps({"done": True}))
    except WebSocketDisconnect:
        pass
