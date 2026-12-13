#include <Wire.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BNO055.h>
#include <math.h>

// --- Wi-Fi & Jetson UDP Configuration ---
const char* WIFI_SSID = "LolipopsNet";
const char* WIFI_PASS = "lolipops123";

const char* JETSON_IP = "10.42.0.1";
const uint16_t UDP_PORT = 5001;

// --- Analog / sEMG Pad Configuration ---
const int PAD_ADC_PIN = A0;

// Choose attenuation based on expected signal swing:
// ADC_11db  -> up to ~3.3V (VREF ~ 3.30f)
// ADC_6db   -> up to ~1.5-2.0V (VREF ~ 1.75f)
// ADC_2_5db -> up to ~1.1-1.3V (VREF ~ 1.25f)
// ADC_0db   -> up to ~1.1V (VREF ~ 1.10f)
const adc_attenuation_t PAD_ATTEN = ADC_6db;
const float ADC_VREF = 1.75f;
const float ADC_MAX_COUNTS = 4095.0f; // 12-bit ADC

// Oversampling: 16 samples = 4^2 -> right-shift by 4 (or divide by 16.0f)
const int OVERSAMPLE_COUNT = 16;
const int OVERSAMPLE_SHIFT = 4;
const float ENV_ALPHA = 0.25f;

// --- Sensor Configuration ---
Adafruit_BNO055 bno = Adafruit_BNO055(55, 0x28, &Wire);
WiFiUDP udp;

unsigned long lastSendMs = 0;
const unsigned long SEND_INTERVAL_MS = 20; // 50 Hz
float emgEnvelopeVolts = 0.0f;
bool emgEnvInitialized = false;

void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;

  Serial.print("Connecting to ");
  Serial.println(WIFI_SSID);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  unsigned long startAttempt = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startAttempt < 10000) {
    delay(250);
    Serial.print(".");
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWi-Fi connected!");
    Serial.print("ESP32 IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\nWi-Fi connection timed out. Will retry in loop.");
  }
}

void readPadSignal(float &avgCountsOut, float &voltsOut, float &mvOut, float &envVoltsOut, float &envMvOut) {
  uint32_t sumCounts = 0;
  float sumSqVolts = 0.0f;

  for (int i = 0; i < OVERSAMPLE_COUNT; i++) {
    int sample = analogRead(PAD_ADC_PIN);
    sumCounts += static_cast<uint32_t>(sample);
    float v = (sample / ADC_MAX_COUNTS) * ADC_VREF;
    sumSqVolts += v * v;
  }

  // Right-shift by 4 for 16 samples (exact integer average before float conversion)
  uint32_t shiftedAvg = sumCounts >> OVERSAMPLE_SHIFT;
  avgCountsOut = static_cast<float>(sumCounts) / static_cast<float>(OVERSAMPLE_COUNT);

  voltsOut = (shiftedAvg / ADC_MAX_COUNTS) * ADC_VREF;
  mvOut = voltsOut * 1000.0f;

  float rmsVolts = sqrtf(sumSqVolts / static_cast<float>(OVERSAMPLE_COUNT));
  if (!emgEnvInitialized) {
    emgEnvelopeVolts = rmsVolts;
    emgEnvInitialized = true;
  } else {
    emgEnvelopeVolts = (ENV_ALPHA * rmsVolts) + ((1.0f - ENV_ALPHA) * emgEnvelopeVolts);
  }
  envVoltsOut = emgEnvelopeVolts;
  envMvOut = emgEnvelopeVolts * 1000.0f;
}

const char* describeArmState(float pitchDeg, float rollDeg, float envMv) {
  if (pitchDeg > 35.0f && envMv > 150.0f) {
    return "ARM_RAISED_ACTIVE";
  } else if (pitchDeg > 35.0f) {
    return "ARM_RAISED_RELAXED";
  } else if (pitchDeg < -35.0f && envMv > 150.0f) {
    return "ARM_LOWERED_ACTIVE";
  } else if (pitchDeg < -35.0f) {
    return "ARM_LOWERED_RELAXED";
  } else if (envMv > 200.0f || fabsf(rollDeg) > 45.0f) {
    return "ARM_MID_TWIST_OR_LOAD";
  }
  return "ARM_NEUTRAL";
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  analogReadResolution(12);
  analogSetPinAttenuation(PAD_ADC_PIN, PAD_ATTEN);
  pinMode(PAD_ADC_PIN, INPUT);

  Wire.begin(A4, A5);
  Wire.setClock(100000);

  if (!bno.begin(OPERATION_MODE_IMUPLUS)) {
    Serial.println("ERROR: BNO055 not detected! Check A4/A5 wiring and 0x28/0x29 address.");
    while (1) {
      delay(1000);
    }
  }

  delay(500);
  bno.setExtCrystalUse(true);
  Serial.println("BNO055 initialized.");

  connectWiFi();
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    connectWiFi();
    delay(500);
    return;
  }

  unsigned long now = millis();
  if (now - lastSendMs < SEND_INTERVAL_MS) {
    return;
  }
  lastSendMs = now;

  imu::Vector<3> euler = bno.getVector(Adafruit_BNO055::VECTOR_EULER);
  imu::Vector<3> linAcc = bno.getVector(Adafruit_BNO055::VECTOR_LINEARACCEL);

  uint8_t sys, gyro, accel, mag;
  bno.getCalibration(&sys, &gyro, &accel, &mag);

  float avgCounts = 0.0f;
  float padVolts = 0.0f;
  float padMv = 0.0f;
  float padEnvVolts = 0.0f;
  float padEnvMv = 0.0f;
  readPadSignal(avgCounts, padVolts, padMv, padEnvVolts, padEnvMv);

  // CSV fields:
  // timestamp_ms,heading,roll,pitch,ax,ay,az,cal_sys,cal_gyro,cal_accel,cal_mag,avg_counts,pad_v,pad_mv,pad_env_v,pad_env_mv
  char packet[256];
  snprintf(packet, sizeof(packet),
           "%lu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%u,%u,%u,%u,%.2f,%.4f,%.2f,%.4f,%.2f\n",
           now,
           euler.x(), euler.y(), euler.z(),
           linAcc.x(), linAcc.y(), linAcc.z(),
           sys, gyro, accel, mag,
           avgCounts, padVolts, padMv, padEnvVolts, padEnvMv);

  udp.beginPacket(JETSON_IP, UDP_PORT);
  udp.print(packet);
  udp.endPacket();

  const char* armState = describeArmState(euler.z(), euler.y(), padEnvMv);
  Serial.printf("t=%lums | H=%.1f R=%.1f P=%.1f | cnt=%.1f pad=%.4fV (%.1fmV) env=%.1fmV | %s\n",
                now, euler.x(), euler.y(), euler.z(),
                avgCounts, padVolts, padMv, padEnvMv, armState);
}