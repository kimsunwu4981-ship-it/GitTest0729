# 베어링 예지보전 디지털 트윈 — 프로토타입

8주 가이드에 따라 구축한 결함 진단 → 열화 추적 → RUL 예측 → 실시간 트윈 대시보드.

## 실행 방법

```bash
# 대시보드 서버
.venv\Scripts\python.exe -m uvicorn server:app --port 8000
# 브라우저에서 http://127.0.0.1:8000  (특정 시점부터: /?start=95)
```

## 폴더 구조

```
src/                     핵심 모듈
  bearing_freqs.py       SKF 6205 결함 특성 주파수 (BPFO/BPFI/BSF/FTF)
  cwru.py                CWRU .npz 로더 (fs 자동 판별)
  envelope.py            엔벨로프 스펙트럼, 결함 자동 판정 (v1 고정대역 / v2 첨도 대역선택)
  health.py              건전성 지표(RMS/kurtosis/peak/crest), 3단계 상태 판정
  rul.py                 지수 열화 모델 피팅 RUL (kurtosis 게이트 포함)
scripts/                 주차별 분석 스크립트
  week1_spectrum.py      1주차: 원시 FFT 스펙트럼 비교
  week2_diagnose.py      2주차: 48파일 confusion matrix (v1)
  week2_diagnose_v2.py   2주차: 대역 자동선택 + 고조파 합산 (v2)
  week3_degradation.py   3주차: Bearing1_1 열화 곡선 + 상태 전이
  week4_rul.py           4주차: Bearing1_1 alpha-lambda
  week4_rul_multi.py     4주차: 임의 베어링 alpha-lambda (인자로 지정)
  phyphox_replay.py      실측: Phyphox CSV 재생 / 원격 스트리밍 → /ingest
server.py                FastAPI + WebSocket 재생 서버 + /ingest 실측 수신
static/index.html        단일 HTML 대시보드 (Three.js 3D + Chart.js)
esp32/vibration_sender/  ESP32 + MPU-6050 펌웨어 스케치
data/                    CWRU(.npz), XJTU-SY(Bearing1_1~1_3) — git 제외 권장
outputs/                 그림·특징값 CSV 산출물
```

## 데이터 출처

- CWRU: https://github.com/srigas/CWRU_Bearing_NumPy (정리본, git clone)
- XJTU-SY: rul-datasets 미러 zip에서 HTTP Range로 필요한 베어링만 추출
  (`https://kr0k0tsch.de/rul-datasets/XJTU-SY.zip`, 전체 5.4GB 중 35Hz12kN
  Bearing1_1/1_2/1_3 ≈ 550MB만 사용)

## 핵심 결과 요약

| 주차 | 내용 | 결과 |
|---|---|---|
| 1 | 결함 특성 주파수 + 원시 FFT | BPFO 107.4 / BPFI 162.2 Hz — 이론값 일치 |
| 2 | 엔벨로프 분석 자동 판정 | 가이드 검증 매트릭스(1797rpm 4파일) 4/4 |
| 2 | 확장 48파일 평가 | v1 60%, v2 63% — 볼 결함 다수는 문헌상으로도 엔벨로프 진단 불가 |
| 3 | Bearing1_1 열화 추적 | kurtosis 경보 78분 → RMS 열화 79분 → 사망 123분 |
| 4 | RUL 지수 피팅 | 점진 열화(1_3) 안정 성장 구간에서 ±30% 수렴, 돌발 파손(1_1)은 알람이 담당 |
| 5~6 | 트윈 대시보드 | 3D 모델 + 실시간 엔벨로프 + RUL 카운트다운 + 상태등 |
| 7~8 | 실물 연동(SW) | POST /ingest + 실물 채널 카드 + ESP32 펌웨어/Phyphox 경로 준비 |
