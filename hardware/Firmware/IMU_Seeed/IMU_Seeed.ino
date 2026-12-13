#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include "LSM6DS3.h"

const char* SSID = "LolipopsNet";
const char* PASS = "lolipops123";
const char* JETSON_IP = "10.42.0.1";
const uint16_t JETSON_PORT = 5002;

// Adjust I2C address (0x6A or 0x6B) or SDA/SCL pins if needed for your board/wiring
LSM6DS3 myIMU(I2C_MODE, 0x6A);
WiFiUDP udp;

unsigned long lastReconnectAttempt = 0;
unsigned long lastStatusPrint = 0;
unsigned long seq = 0;
bool wasConnected = false;

void startWiFiConnection() {
  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.disconnect(true, true); // second 'true' clears stale cached AP state
  delay(200);
  WiFi.begin(SSID, PASS);
}

void ensureWiFi() {
  wl_status_t status = WiFi.status();
  unsigned long now = millis();

  if (status == WL_CONNECTED) {
    if (!wasConnected) {
      wasConnected = true;
      Serial.print("WiFi connected! IP: ");
      Serial.println(WiFi.localIP());
    }
    return;
  }

  wasConnected = false;

  if (now - lastStatusPrint >= 3000) {
    lastStatusPrint = now;
    Serial.print("Waiting for WiFi... status=");
    Serial.println((int)status);
  }

  if (now - lastReconnectAttempt >= 15000) {
    lastReconnectAttempt = now;
    Serial.println("Retrying WiFi.begin()...");
    startWiFiConnection();
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);

  Wire.begin();  // Or Wire.begin(SDA_PIN, SCL_PIN) if using custom I2C pins

  // Optional tuning before myIMU.begin() (uncomment/adjust as needed):
  // myIMU.settings.gyroRange = 2000;        // dps: 125, 245, 500, 1000, 2000
  // myIMU.settings.accelRange = 4;          // g: 2, 4, 8, 16
  // myIMU.settings.gyroODRFrequency = 104;  // Hz
  // myIMU.settings.accelODRFrequency = 104; // Hz

  if (myIMU.begin() != 0) {
    Serial.println("LSM6DS3 init failed!");
  } else {
    Serial.println("LSM6DS3 init OK.");
  }

  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(false);
  WiFi.setSleep(false);

  WiFi.onEvent([](WiFiEvent_t event, WiFiEventInfo_t info) {
    if (event == ARDUINO_EVENT_WIFI_STA_DISCONNECTED) {
      Serial.print("Disconnect reason: ");
      Serial.println(info.wifi_sta_disconnected.reason);
    }
  });

  lastReconnectAttempt = millis();
  startWiFiConnection();
}

void loop() {
  ensureWiFi();

  if (WiFi.status() == WL_CONNECTED) {
    float ax = myIMU.readFloatAccelX();
    float ay = myIMU.readFloatAccelY();
    float az = myIMU.readFloatAccelZ();

    float gx = myIMU.readFloatGyroX();
    float gy = myIMU.readFloatGyroY();
    float gz = myIMU.readFloatGyroZ();

    float tempC = myIMU.readTempC();

    udp.beginPacket(JETSON_IP, JETSON_PORT);
    udp.printf("imu,seq=%lu,t=%lu,ax=%.3f,ay=%.3f,az=%.3f,gx=%.3f,gy=%.3f,gz=%.3f,temp=%.2f\n",
               seq++, millis(), ax, ay, az, gx, gy, gz, tempC);
    udp.endPacket();
  }

  delay(10);  // ~100 Hz max loop pace
}