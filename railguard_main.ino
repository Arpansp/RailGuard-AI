#include <Wire.h>
#include <WiFi.h>
#include <math.h>

#include "abnormality_model.h"
#include "distance_model.h"

// ============================================================
// RAILGUARD AI - ESP32-S3 ON-DEVICE ML FIRMWARE
// MPU6050 + Random Forest classifier + distance regressor
// Wi-Fi Station mode: ESP32 and laptop join the same hotspot.
// ============================================================

// ---------------- PIN CONFIGURATION ----------------
#define SDA_PIN       8
#define SCL_PIN       9
#define MOTOR_PIN     10      // Vibration module IN/SIG pin (digital control)
#define MOTOR_SWITCH_PIN 12  // SPST: GPIO12 to GND; external 10k pull-up to 3.3V
#define GREEN_LED     4
#define RED_LED       5
#define BUZZER_PIN    6

// ---------------- MPU6050 ----------------
uint8_t mpuAddress = 0x68;
bool mpuReady = false;
#define REG_PWR_MGMT   0x6B
#define REG_SMPLRT     0x19
#define REG_CONFIG     0x1A
#define REG_GYRO_CFG   0x1B
#define REG_ACCEL_CFG  0x1C
#define REG_ACCEL_X    0x3B

// ---------------- WI-FI ----------------
const char* WIFI_SSID = "wifi_name";
const char* WIFI_PASSWORD = "password"; // Enter your hotspot password locally.
const uint16_t TCP_PORT = 5000;
WiFiServer server(TCP_PORT);
WiFiClient tcpClient;

// ---------------- SAMPLING / MODELS ----------------
static const uint32_t SERIAL_BAUD = 921600;
static const uint32_t SAMPLE_INTERVAL_US = 5000; // 200 Hz
static const int CLASS_WINDOW = 100;             // 0.5 seconds
static const int DIST_WINDOW = 8000;             // 40 seconds at 200 Hz
static const float ACCEL_COUNTS_PER_G = 16384.0f; // MPU6050 +/-2g

// Classifier feature order:
// AX_RMS, AY_RMS, AZ_RMS, Resultant_RMS,
// AX_PeakToPeak, AY_PeakToPeak, AZ_PeakToPeak
float classX[CLASS_WINDOW], classY[CLASS_WINDOW], classZ[CLASS_WINDOW];
int classCount = 0;

// Distance model was trained on 40-second recordings.
// Keep a rolling 8000-sample window to match that duration.
float distX[DIST_WINDOW], distY[DIST_WINDOW], distZ[DIST_WINDOW];
int distIndex = 0;
int distCount = 0;
uint32_t lastDistancePredictionMs = 0;

bool streaming = true; // Starts enabled at boot; retained for dashboard command compatibility.
bool motorReady = false;
int motorSwitchStableState = HIGH;
int motorSwitchLastReading = HIGH;
uint32_t motorSwitchLastChangeMs = 0;
bool wifiServerStarted = false;
uint32_t nextSampleTime = 0;
int currentPWM = 0; // Motor state is determined by the SPST switch.
int currentDistance = 0; // retained for existing DISTANCE= command / CSV compatibility
String serialCommandBuffer;
String tcpCommandBuffer;

float latestDistanceCm = -1.0f;
int latestClassIndex = 1; // model index 1 maps to NORMAL; 0 maps to ABNORMAL
const char* latestLabel = "NORMAL";

// ---------------- ALERT STATES ----------------
enum AlertState { NORMAL_STATE, WARNING_STATE, ABNORMAL_STATE };
AlertState currentAlert = NORMAL_STATE;

void writeRegister(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(mpuAddress);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

bool readMPU(int16_t &ax, int16_t &ay, int16_t &az) {
  Wire.beginTransmission(mpuAddress);
  Wire.write(REG_ACCEL_X);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)mpuAddress, (uint8_t)6, (uint8_t)true) != 6) return false;
  ax = (int16_t)((Wire.read() << 8) | Wire.read());
  ay = (int16_t)((Wire.read() << 8) | Wire.read());
  az = (int16_t)((Wire.read() << 8) | Wire.read());
  return true;
}

// The 3-pin vibration motor module has its own driver. GPIO10 drives its IN pin
// as a digital ON/OFF signal; the module VCC is powered from external 5V.
// The external 5V supply GND MUST be connected to ESP32 GND.
void applyMotorSwitchState() {
  // SPST closed to GND = ON; open = OFF.
  // Keep GPIO10 actively driven LOW in the OFF state (not floating/PWM).
  const bool switchOn = (motorSwitchStableState == LOW);
  digitalWrite(MOTOR_PIN, switchOn ? HIGH : LOW);
  currentPWM = switchOn ? 100 : 0;
}

void setMotorPWM(int percent) {
  // The physical SPST switch is the only authority for motor ON/OFF.
  // Serial/dashboard PWM commands cannot override the switch.
  (void)percent;
  applyMotorSwitchState();
}

// External bias: 10 kOhm from GPIO12 to 3.3V. SPST connects GPIO12 to GND.
// Switch closed (LOW) = motor ON; switch open (HIGH) = motor OFF.
void pollMotorSwitch() {
  int reading = digitalRead(MOTOR_SWITCH_PIN);
  if (reading != motorSwitchLastReading) {
    motorSwitchLastChangeMs = millis();
    motorSwitchLastReading = reading;
  }

  if (millis() - motorSwitchLastChangeMs >= 30 && reading != motorSwitchStableState) {
    motorSwitchStableState = reading;
    Serial.println(motorSwitchStableState == LOW ? "# SPST ON - MOTOR ON" : "# SPST OFF - MOTOR OFF");
  }

  // Re-assert the defined output on every loop iteration.
  // OFF is a steady LOW output, not a PWM value or floating pin.
  applyMotorSwitchState();
}

void setAlert(AlertState state) {
  currentAlert = state;
  if (state == NORMAL_STATE) {
    digitalWrite(GREEN_LED, HIGH); digitalWrite(RED_LED, LOW); digitalWrite(BUZZER_PIN, LOW);
  } else if (state == WARNING_STATE) {
    digitalWrite(GREEN_LED, LOW); digitalWrite(RED_LED, HIGH); digitalWrite(BUZZER_PIN, LOW);
  } else {
    digitalWrite(GREEN_LED, LOW); digitalWrite(RED_LED, HIGH); digitalWrite(BUZZER_PIN, HIGH);
  }
}

void sendLine(const String &line) {
  if (tcpClient && tcpClient.connected()) tcpClient.println(line);
}

void sendCSVHeader() {
  // Keep the original six-column raw sensor CSV format.
  sendLine("timestamp_us,distance_cm,pwm_percent,ax_raw,ay_raw,az_raw");
}

void printPrediction(const char* source) {
  String msg = "#ML," + String(millis()) + "," + String(latestLabel) + ",";
  msg += (latestDistanceCm >= 0.0f) ? String(latestDistanceCm, 2) : String("NA");
  msg += "," + String(source);
  Serial.println(msg);
  sendLine(msg);
}

// Remove each axis mean (gravity / DC offset), then calculate RMS and PTP.
void runClassifier() {
  float mx = 0, my = 0, mz = 0;
  for (int i = 0; i < CLASS_WINDOW; i++) {
    mx += classX[i]; my += classY[i]; mz += classZ[i];
  }
  mx /= CLASS_WINDOW; my /= CLASS_WINDOW; mz /= CLASS_WINDOW;

  float sx = 0, sy = 0, sz = 0;
  float minX = 1e9f, minY = 1e9f, minZ = 1e9f;
  float maxX = -1e9f, maxY = -1e9f, maxZ = -1e9f;
  for (int i = 0; i < CLASS_WINDOW; i++) {
    float x = classX[i] - mx, y = classY[i] - my, z = classZ[i] - mz;
    sx += x*x; sy += y*y; sz += z*z;
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  float rx = sqrtf(sx / CLASS_WINDOW);
  float ry = sqrtf(sy / CLASS_WINDOW);
  float rz = sqrtf(sz / CLASS_WINDOW);
  float features[7] = {
    rx, ry, rz, sqrtf(rx*rx + ry*ry + rz*rz),
    maxX-minX, maxY-minY, maxZ-minZ
  };

  // Verified mapping from the original sklearn estimator:
  // classes_[0] = ABNORMAL, classes_[1] = NORMAL.
  latestClassIndex = abnormality_model_predict(features, 7);
  latestLabel = (latestClassIndex == 0) ? "ABNORMAL" : "NORMAL";
  if (latestClassIndex == 0) setAlert(ABNORMAL_STATE);
  else setAlert(NORMAL_STATE);

  Serial.printf("#FEATURES,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                features[0], features[1], features[2], features[3],
                features[4], features[5], features[6]);
  printPrediction("CLASSIFIER");
}

// Distance features are axis RMS over a 40-second rolling window.
// The window duration matches the known model-training recording duration;
// exact training preprocessing still needs confirmation.
void runDistanceRegressor() {
  float mx = 0, my = 0, mz = 0;
  for (int i = 0; i < DIST_WINDOW; i++) {
    mx += distX[i]; my += distY[i]; mz += distZ[i];
  }
  mx /= DIST_WINDOW; my /= DIST_WINDOW; mz /= DIST_WINDOW;

  float sx = 0, sy = 0, sz = 0;
  for (int i = 0; i < DIST_WINDOW; i++) {
    float x = distX[i] - mx, y = distY[i] - my, z = distZ[i] - mz;
    sx += x*x; sy += y*y; sz += z*z;
  }
  float features[3] = {
    sqrtf(sx / DIST_WINDOW),
    sqrtf(sy / DIST_WINDOW),
    sqrtf(sz / DIST_WINDOW)
  };
  latestDistanceCm = distance_model_predict(features, 3);
  Serial.printf("#DIST_FEATURES,%.6f,%.6f,%.6f\n", features[0], features[1], features[2]);
  printPrediction("DISTANCE");
}

void handleCommand(String command) {
  command.trim();
  command.toUpperCase();
  if (command == "START") {
    streaming = true; sendCSVHeader();
    Serial.println("# DATA STREAM ENABLED - SENSOR AND ML ALREADY RUNNING");
  } else if (command == "STOP") {
    streaming = false;
    Serial.println("# DASHBOARD STREAM FLAG OFF - SENSOR AND ML CONTINUE RUNNING");
  } else if (command == "MOTOR_ON" || command == "MOTOR_OFF" || command.startsWith("PWM=")) {
    Serial.println("# MOTOR IS CONTROLLED ONLY BY SPST SWITCH ON GPIO12");
  } else if (command.startsWith("DISTANCE=")) {
    currentDistance = constrain(command.substring(9).toInt(), 0, 30);
    Serial.printf("# DISTANCE %d CM\n", currentDistance);
  } else if (command == "NORMAL") {
    setAlert(NORMAL_STATE);
  } else if (command == "WARNING") {
    setAlert(WARNING_STATE);
  } else if (command == "ABNORMAL") {
    setAlert(ABNORMAL_STATE);
  } else if (command.length()) {
    Serial.print("# UNKNOWN COMMAND: "); Serial.println(command);
  }
}

void pollSerialCommands() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (serialCommandBuffer.length()) { handleCommand(serialCommandBuffer); serialCommandBuffer = ""; }
    } else if (serialCommandBuffer.length() < 48) serialCommandBuffer += c;
  }
}

void pollWiFiCommands() {
  while (tcpClient && tcpClient.connected() && tcpClient.available()) {
    char c = (char)tcpClient.read();
    if (c == '\n' || c == '\r') {
      if (tcpCommandBuffer.length()) { handleCommand(tcpCommandBuffer); tcpCommandBuffer = ""; }
    } else if (tcpCommandBuffer.length() < 48) tcpCommandBuffer += c;
  }
}

void handleWiFiClient() {
  if (!tcpClient || !tcpClient.connected()) {
    if (tcpClient) tcpClient.stop();
    tcpCommandBuffer = "";
    WiFiClient incoming = server.available();
    if (incoming) {
      tcpClient = incoming;
      tcpClient.setNoDelay(true);
      Serial.println("# TCP CLIENT CONNECTED");
      sendCSVHeader();
    }
  }
}

void collectLiveSample() {
  // Standalone operation: sensor acquisition and ML inference run continuously
  // from boot. START/STOP commands never gate MPU6050 sampling.
  if (!mpuReady) return;
  uint32_t now = micros();
  if ((int32_t)(now - nextSampleTime) < 0) return;
  nextSampleTime += SAMPLE_INTERVAL_US;

  int16_t axRaw, ayRaw, azRaw;
  if (!readMPU(axRaw, ayRaw, azRaw)) {
    Serial.println("# WARNING: MPU6050 READ FAILED");
    return;
  }

  // Convert raw accelerometer counts to g. Both models were exported
  // from features expressed in g-scale vibration units.
  float ax = (float)axRaw / ACCEL_COUNTS_PER_G;
  float ay = (float)ayRaw / ACCEL_COUNTS_PER_G;
  float az = (float)azRaw / ACCEL_COUNTS_PER_G;

  classX[classCount] = ax; classY[classCount] = ay; classZ[classCount] = az;
  classCount++;

  distX[distIndex] = ax; distY[distIndex] = ay; distZ[distIndex] = az;
  distIndex = (distIndex + 1) % DIST_WINDOW;
  if (distCount < DIST_WINDOW) distCount++;

  uint32_t timestamp = micros();
  if (tcpClient && tcpClient.connected()) {
    tcpClient.printf("%lu,%d,%d,%d,%d,%d\n", (unsigned long)timestamp,
                     currentDistance, currentPWM, axRaw, ayRaw, azRaw);
  } else {
    Serial.printf("%lu,%d,%d,%d,%d,%d\n", (unsigned long)timestamp,
                  currentDistance, currentPWM, axRaw, ayRaw, azRaw);
  }

  if (classCount >= CLASS_WINDOW) {
    runClassifier();
    classCount = 0;
  }

  // Do not calculate distance until a full 40 seconds of samples exist.
  if (distCount == DIST_WINDOW && millis() - lastDistancePredictionMs >= 5000) {
    runDistanceRegressor();
    lastDistancePredictionMs = millis();
  }

  // Skip missed sample slots rather than producing a burst of stale samples.
  if ((int32_t)(micros() - nextSampleTime) >= (int32_t)SAMPLE_INTERVAL_US)
    nextSampleTime = micros() + SAMPLE_INTERVAL_US;
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(800);

  // ---------------- GPIO / MOTOR FIRST ----------------
  pinMode(GREEN_LED, OUTPUT);
  pinMode(RED_LED, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(MOTOR_SWITCH_PIN, INPUT); // External 10k pull-up from GPIO12 to 3.3V.
  pinMode(MOTOR_PIN, OUTPUT);       // GPIO10 -> vibration module IN/SIG.
  digitalWrite(MOTOR_PIN, LOW);     // Force motor OFF immediately at boot.
  delay(20);
  motorSwitchStableState = digitalRead(MOTOR_SWITCH_PIN);
  motorSwitchLastReading = motorSwitchStableState;
  motorSwitchLastChangeMs = millis();
  applyMotorSwitchState();          // Apply the actual switch position.

  setAlert(NORMAL_STATE);
  motorReady = true; // Digital output pin configured successfully.

  Serial.println("# MOTOR MODULE CONTROL INITIALIZED - DIGITAL ON/OFF");
  Serial.println("# MODULE IN/SIG: GPIO10; MODULE VCC: EXTERNAL 5V; COMMON GND REQUIRED");
  Serial.println("# SPST SWITCH: GPIO12 TO GND; EXTERNAL 10K PULL-UP TO 3.3V");
  Serial.println(motorSwitchStableState == LOW ? "# SWITCH ON - MOTOR ON" : "# SWITCH OFF - MOTOR OFF (GPIO10 HELD LOW)");
  Serial.println("# MOTOR OUTPUT READY: YES");

  // ---------------- MPU6050 INITIALIZATION ----------------
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);

  // Check both commonly used MPU6050 I2C addresses.
  mpuAddress = 0x68;
  Wire.beginTransmission(mpuAddress);
  byte err68 = Wire.endTransmission();

  if (err68 != 0) {
    mpuAddress = 0x69;
    Wire.beginTransmission(mpuAddress);
    byte err69 = Wire.endTransmission();
    mpuReady = (err69 == 0);
  } else {
    mpuReady = true;
  }

  if (mpuReady) {
    writeRegister(REG_PWR_MGMT, 0x00);
    delay(100);
    writeRegister(REG_CONFIG, 0x03);
    writeRegister(REG_SMPLRT, 0x04);
    writeRegister(REG_ACCEL_CFG, 0x00); // +/-2g
    writeRegister(REG_GYRO_CFG, 0x00);
    Serial.printf("# MPU6050 FOUND AT 0x%02X\n", mpuAddress);
    Serial.println("# MPU6050 READY - 200 HZ");
  } else {
    Serial.println("# ERROR: MPU6050 NOT FOUND AT 0x68 OR 0x69");
    Serial.println("# CHECK SDA=GPIO8, SCL=GPIO9, VCC, GND, AND I2C CONNECTIONS");
    Serial.println("# MOTOR AND WIFI WILL CONTINUE TO WORK");
  }

  // ---------------- WI-FI ----------------
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);              // Avoid power-save related drops during streaming
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("# CONNECTING TO HOTSPOT");
  uint32_t wifiStart = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - wifiStart < 20000) {
    delay(500);
    Serial.print('.');
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    server.begin();
    wifiServerStarted = true;
    Serial.println("# WIFI CONNECTED");
    Serial.print("# ESP32 IP: ");
    Serial.println(WiFi.localIP());
    Serial.printf("# TCP PORT: %u\n", TCP_PORT);
  } else {
    Serial.println("# WIFI CONNECTION FAILED - LOCAL SERIAL TEST MODE");
    Serial.println("# Check SSID, password, and 2.4 GHz hotspot compatibility.");
  }

  nextSampleTime = micros();
  Serial.println("# RAILGUARD AI ML FIRMWARE READY");
  Serial.println("# CLASSIFIER WINDOW: 100 SAMPLES / 0.5 SEC");
  Serial.println("# DISTANCE WINDOW: 8000 SAMPLES / 40 SEC");
  if (mpuReady) {
    Serial.println("# STANDALONE MODE: SENSOR SAMPLING AND ML STARTED AUTOMATICALLY");
    Serial.println("# MOTOR MODULE IN (GPIO10) IS CONTROLLED BY THE SPST SWITCH ON GPIO12");
  } else {
    Serial.println("# SENSOR UNAVAILABLE: CHECK MPU6050 WIRING; MOTOR OUTPUT REMAINS ACTIVE");
  }
}

void loop() {
  // Recover Wi-Fi and start the TCP server even if the hotspot was
  // unavailable during setup(). Do not block sensor/motor control.
  static uint32_t lastReconnectAttempt = 0;
  if (WiFi.status() == WL_CONNECTED) {
    if (!wifiServerStarted) {
      server.begin();
      wifiServerStarted = true;
      Serial.println("# WIFI RECONNECTED - TCP SERVER STARTED");
      Serial.print("# ESP32 IP: ");
      Serial.println(WiFi.localIP());
    }
  } else {
    wifiServerStarted = false;
    if (millis() - lastReconnectAttempt >= 15000) {
      lastReconnectAttempt = millis();
      Serial.println("# WIFI DISCONNECTED - RETRYING");
      WiFi.reconnect();
    }
  }

  pollMotorSwitch();
  if (wifiServerStarted) handleWiFiClient();
  pollWiFiCommands();
  pollSerialCommands();
  collectLiveSample(); // Always samples and runs ML when MPU6050 is present.
}
