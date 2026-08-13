/*
 * 7~8주차 실물 연동: ESP32 + MPU-6050 진동 특징값 전송기
 *
 * 배선 (I2C):
 *   MPU-6050 VCC -> 3V3, GND -> GND, SDA -> GPIO21, SCL -> GPIO22
 *
 * 동작:
 *   1초 동안 가속도(z축)를 최대한 빠르게 샘플링(~1kHz)
 *   -> RMS / kurtosis / peak / crest 계산
 *   -> WiFi로 서버의 POST /ingest 에 JSON 전송
 *
 * 라이브러리: Adafruit MPU6050, Adafruit Unified Sensor, ArduinoJson
 */
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <ArduinoJson.h>
#include <HTTPClient.h>
#include <WiFi.h>
#include <Wire.h>

const char* WIFI_SSID = "YOUR_WIFI";
const char* WIFI_PASS = "YOUR_PASSWORD";
// 대시보드 서버 PC의 LAN IP로 변경 (ipconfig로 확인)
const char* INGEST_URL = "http://192.168.0.10:8000/ingest";

Adafruit_MPU6050 mpu;
const int N = 1024;          // 1초 분량 버퍼 (~1kHz)
float buf[N];

void setup() {
  Serial.begin(115200);
  if (!mpu.begin()) {
    Serial.println("MPU6050 not found");
    while (true) delay(100);
  }
  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setFilterBandwidth(MPU6050_BAND_260_HZ);

  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) { delay(300); Serial.print("."); }
  Serial.println("\nWiFi OK: " + WiFi.localIP().toString());
}

void loop() {
  // 1) 1초간 샘플링
  int n = 0;
  unsigned long t0 = millis();
  sensors_event_t a, g, temp;
  while (millis() - t0 < 1000 && n < N) {
    mpu.getEvent(&a, &g, &temp);
    buf[n++] = a.acceleration.z;   // 진동 방향에 맞는 축 선택
  }

  // 2) 평균 제거 후 특징값 계산
  float mean = 0;
  for (int i = 0; i < n; i++) mean += buf[i];
  mean /= n;
  float sq = 0, peak = 0, m4 = 0;
  for (int i = 0; i < n; i++) {
    float x = buf[i] - mean;
    sq += x * x;
    if (fabsf(x) > peak) peak = fabsf(x);
  }
  float var = sq / n;
  float rms = sqrtf(var);
  for (int i = 0; i < n; i++) {
    float x = buf[i] - mean;
    m4 += x * x * x * x;
  }
  float kurt = (m4 / n) / (var * var) - 3.0f;   // excess kurtosis
  float crest = (rms > 0) ? peak / rms : 0;

  // 3) 서버 전송
  if (WiFi.status() == WL_CONNECTED) {
    HTTPClient http;
    http.begin(INGEST_URL);
    http.addHeader("Content-Type", "application/json");
    StaticJsonDocument<192> doc;
    doc["rms"] = rms;
    doc["kurtosis"] = kurt;
    doc["peak"] = peak;
    doc["crest"] = crest;
    doc["source"] = "esp32-mpu6050";
    String body;
    serializeJson(doc, body);
    int code = http.POST(body);
    Serial.printf("n=%d rms=%.4f kurt=%.2f -> HTTP %d\n", n, rms, kurt, code);
    http.end();
  }
}
