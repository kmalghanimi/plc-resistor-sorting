#include <ESP32Servo.h>

constexpr int BELT_PIN = 15;
constexpr int PLC_REQUEST_PIN = 32;
constexpr int SERVO_1_PIN = 26;
constexpr int BASE_PULSE = 1450;
constexpr int BOX_1_PULSE = 540;
constexpr int BOX_2_PULSE = 710;
constexpr unsigned long GATE_SETTLE_MS = 700;

Servo servo1;
bool beltRunning = false;
int gatePulse = BASE_PULSE;
int previousPlcLevel = -1;
unsigned long gateChangedAt = 0;

void setBelt(bool run) {
  digitalWrite(BELT_PIN, run ? HIGH : LOW);
  beltRunning = run;
}

void setGate(int pulse) {
  if (pulse == gatePulse) {
    return;
  }

  servo1.writeMicroseconds(pulse);
  gatePulse = pulse;
  gateChangedAt = millis();
}

void setup() {
  digitalWrite(BELT_PIN, LOW);
  pinMode(BELT_PIN, OUTPUT);
  pinMode(PLC_REQUEST_PIN, INPUT_PULLUP);
  Serial.begin(9600);

  servo1.setPeriodHertz(50);
  servo1.attach(SERVO_1_PIN, 500, 2500);
  if (!servo1.attached()) {
    Serial.println("ERROR: PWM attach failed");
    return;
  }

  servo1.writeMicroseconds(BASE_PULSE);
  gateChangedAt = millis();
}

void loop() {
  const int plcLevel = digitalRead(PLC_REQUEST_PIN);
  const bool plcRequest = plcLevel == LOW;
  const bool beltInterrupted = plcRequest && beltRunning;

  if (beltInterrupted) {
    setBelt(false);
    setGate(BASE_PULSE);
  }

  if (plcLevel != previousPlcLevel) {
    previousPlcLevel = plcLevel;
    Serial.println(plcRequest ? "PLC GPIO32: LOW" : "PLC GPIO32: HIGH");
  }

  if (beltInterrupted) {
    Serial.println("BELT: INTERRUPTED");
  }

  if (!Serial.available()) {
    return;
  }

  const int command = Serial.read();
  if (command == '?') {
    Serial.println(servo1.attached() ? "SORT: V3" : "ERROR: PWM attach failed");
    return;
  }

  if (!servo1.attached()) {
    setBelt(false);
    if (command == '1') {
      Serial.println("BELT: BLOCKED");
    }
    return;
  }

  switch (command) {
    case '0':
      setBelt(false);
      setGate(BASE_PULSE);
      break;

    case '1':
      if (!plcRequest && millis() - gateChangedAt >= GATE_SETTLE_MS) {
        setBelt(true);
      } else {
        setBelt(false);
        Serial.println("BELT: BLOCKED");
      }
      break;

    case 'T':  // 2 kΩ -> Box 1
    case 'R':  // 15 Ω -> Box 2
      if (beltRunning || plcRequest) {
        Serial.println("SERVO1: BLOCKED");
      } else {
        setGate(command == 'T' ? BOX_1_PULSE : BOX_2_PULSE);
        Serial.println(command == 'T' ? "SERVO1: BOX 1" : "SERVO1: BOX 2");
      }
      break;
  }
}
