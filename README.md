# RailGuard AI

[![Controller](https://img.shields.io/badge/MCU-ESP32--S3-blue)](https://www.espressif.com/en/products/socs/esp32-s3)
[![Python](https://img.shields.io/badge/Python-3.x-yellow)](https://www.python.org/)
[![ML](https://img.shields.io/badge/TinyML-Random%20Forest%20%2F%20Emlearn-green)](https://github.com/emlearn/emlearn)
[![Platform](https://img.shields.io/badge/Firmware-Arduino%20IDE-orange)](https://www.arduino.cc/en/software)
[![Status](https://img.shields.io/badge/Status-Prototype-brightgreen)]()

**TinyML-based railway track abnormality monitoring on an ESP32-S3.**

RailGuard AI samples three-axis vibration data from an MPU6050 accelerometer and runs two Random Forest models directly on an ESP32-S3 microcontroller. It classifies track conditions (`NORMAL` vs. `ABNORMAL`), estimates vibration distance characteristics, and triggers local LED/buzzer alerts without relying on cloud connectivity. When connected to Wi-Fi, it also streams live telemetry and inference results over TCP to a Streamlit dashboard.

---

## System Architecture

All signal processing and ML inference happen locally on the ESP32-S3. The Wi-Fi link to the dashboard is optional and used strictly for visualization and logging.

```mermaid
flowchart TD
    A[MPU6050 Accelerometer<br/>200 Hz Sampling] --> B[ESP32-S3<br/>100-Sample Windowing]
    B --> C[Feature Extraction<br/>RMS & Peak-to-Peak]
    C --> D[Random Forest Classifier<br/>Abnormality Detection]
    C --> E[Random Forest Regressor<br/>Distance Prediction]
    D --> F[Local Alert Controller]
    E --> F
    F --> G[Status LEDs & Buzzer]
    B -.->|Wi-Fi / TCP Stream| H[Streamlit Dashboard]
    I[SPST Switch] --> J[Vibration Motor Module<br/>Test Excitation]
```

---

## Signal Processing & ML Pipeline

The firmware processes vibration data in fixed time windows and runs C++ models exported from Python via [Emlearn](https://github.com/emlearn/emlearn).

### End-to-End Flow

1. **Acquisition:** The MPU6050 samples three-axis acceleration (`AX`, `AY`, `AZ`) at **200 Hz**.
2. **Windowing:** Readings are buffered into **100-sample windows** (0.5 seconds per window).
3. **Feature Extraction:** Time-domain statistical features are computed on-device for each window.
4. **On-Device Inference:** Compiled C++ Random Forest headers run locally—no external inference server required.
5. **Actuation & Telemetry:** Outputs drive the LEDs and buzzer immediately and stream over Wi-Fi/TCP if the dashboard is connected.

### Models

Models are trained in Python with `scikit-learn` and converted to standalone C++ header files (`firmware/abnormality_model.h` and `firmware/distance_model.h`) using `emlearn`.

| Model | Algorithm | Output | Input Features |
| :--- | :--- | :--- | :--- |
| **Abnormality Detector** | Random Forest Classifier | `NORMAL` / `ABNORMAL` | `AX RMS`, `AY RMS`, `AZ RMS`, `Resultant RMS`, `AX Peak-to-Peak`, `AY Peak-to-Peak`, `AZ Peak-to-Peak` |
| **Distance Estimator** | Random Forest Regressor | Continuous distance estimate | `AX RMS`, `AY RMS`, `AZ RMS` |

---

## Hardware Setup

### Bill of Materials

| Component | Role | Qty |
| :--- | :--- | :---: |
| **ESP32-S3 N16R8** | Main MCU & TinyML inference | 1 |
| **MPU6050** | 3-axis vibration sensing (I²C) | 1 |
| **Vibration Motor Module** | Controlled vibration excitation for testing | 1 |
| **Green LED** | Normal status indicator | 1 |
| **Red LED** | Warning / abnormality indicator | 1 |
| **Buzzer** | Audible abnormality alarm | 1 |
| **SPST Switch** | Manual motor ON/OFF toggle | 1 |
| **External 5V Power Supply** | Dedicated power for the vibration motor | 1 |
| **Resistors** | Current limiting (LEDs) & 10 kΩ pull-up (switch) | As needed |

### Pinout

| Peripheral | Pin / Signal | ESP32-S3 GPIO |
| :--- | :--- | :--- |
| **MPU6050** | SDA | `GPIO 8` |
| **MPU6050** | SCL | `GPIO 9` |
| **Vibration Motor Module** | IN | `GPIO 10` |
| **SPST Switch** | Signal | `GPIO 12` |
| **Green LED** | Anode (via resistor) | `GPIO 4` |
| **Red LED** | Anode (via resistor) | `GPIO 5` |
| **Buzzer** | Signal | `GPIO 6` |

### Power & Wiring Notes

* **MPU6050:** Connect `VCC` to `3.3V` and `GND` to `GND`.
* **Vibration Motor Module:** Connect `VCC` to the **external 5V supply** and `GND` to **common GND**.
* **SPST Switch:** Wire between `GPIO 12` and `GND`, with a **10 kΩ pull-up resistor** between `GPIO 12` and `3.3V`.

> [!IMPORTANT]
> The ESP32-S3 and the external 5V motor power supply **must share a common ground (GND)** for reliable control signals and to prevent erratic behavior.

---

## Alert States

| System State | Green LED (`GPIO 4`) | Red LED (`GPIO 5`) | Buzzer (`GPIO 6`) |
| :--- | :---: | :---: | :---: |
| **NORMAL** | ON | OFF | OFF |
| **WARNING** | OFF | ON | OFF |
| **ABNORMAL** | OFF | ON | ON |

> **Note:** The vibration motor module is independently enabled or disabled via the physical SPST switch.

---

## Getting Started

### Prerequisites

* **Firmware:** Arduino IDE with the **ESP32 Arduino Core** installed
* **Host (Dashboard & ML scripts):** Python 3.x

### 1. Clone the Repository

```bash
git clone [https://github.com/Arpansp/RailGuard-AI.git](https://github.com/Arpansp/RailGuard-AI.git)
cd RailGuard-AI
```

### 2. Set Up the Python Environment

```bash
python -m venv .venv
```

Activate the virtual environment:

* **Windows (PowerShell/CMD):**
  ```bash
  .venv\Scripts\activate
  ```
* **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Flash the ESP32-S3 Firmware

1. Open your firmware sketch in **Arduino IDE**.
2. Place `firmware/abnormality_model.h` and `firmware/distance_model.h` in the same directory as the `.ino` file.
3. Update the Wi-Fi `SSID` and `password` in the sketch if you want live dashboard streaming.
4. Select your **ESP32-S3** board and COM port, then compile and upload.

### 4. Launch the Live Dashboard

Ensure your host machine and the ESP32-S3 are connected to the same Wi-Fi network, then start Streamlit:

```bash
streamlit run python/dashboard.py
```

---

## Dashboard Capabilities

* **Live Telemetry:** Real-time TCP stream of three-axis acceleration and vibration waveforms.
* **Inference Readouts:** Live abnormality status and distance predictions as windows arrive.
* **Diagnostics & History:** Summary statistics, alert logs, and loaded model metadata.

---

## Tech Stack

| Layer | Tools & Libraries |
| :--- | :--- |
| **Hardware** | ESP32-S3, MPU6050 |
| **Embedded** | C++, Arduino Core for ESP32 |
| **Machine Learning** | Python, Scikit-learn, Joblib, Emlearn |
| **Data & Visualization** | NumPy, Pandas, Matplotlib, Streamlit |
| **Networking** | Wi-Fi, TCP/IP |

---

## Roadmap

* Evaluate higher-precision industrial accelerometers.
* Expand datasets with field-recorded railway track vibrations.
* Benchmark additional TinyML architectures for improved classification accuracy.
* Add GPS tagging to map detected abnormalities to track coordinates.
* Support long-term vibration trend logging and anomaly drift tracking.

---

## Disclaimer

RailGuard AI is an academic research prototype built for educational and experimental purposes. Its models and alerts have **not** been certified or validated for operational railway safety or live railway infrastructure deployment.

---

## Contributors

* **Arpan Senapati**
* **Ronit Pattnaik**
* **Sahil Kanta Sahoo**
* **Dibyaprakash Kanungo**
* **Roshan Subudhi**

## License

Intended for educational and research use.
