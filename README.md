# 🚆 RailGuard AI

RailGuard AI is a TinyML-based railway track abnormality monitoring system using ESP32-S3 and MPU6050 vibration sensing. It uses on-device machine learning for real-time abnormality classification and distance prediction, with automated alerts through LEDs and a buzzer, standalone operation, and a live Wi-Fi dashboard for monitoring.

### TinyML-Based Railway Track Abnormality Monitoring System

![ESP32](https://img.shields.io/badge/Controller-ESP32--S3-blue)
![Python](https://img.shields.io/badge/Python-3.x-yellow)
![Machine Learning](https://img.shields.io/badge/ML-Random%20Forest-green)
![Platform](https://img.shields.io/badge/Platform-Arduino%20IDE-orange)
![Status](https://img.shields.io/badge/Project-Prototype-success)

## 📌 Overview

**RailGuard AI** is a TinyML-based railway track abnormality monitoring system designed to identify potential track irregularities through vibration analysis.

The system uses an ESP32-S3 microcontroller and an MPU6050 accelerometer to collect vibration data. Machine learning models deployed directly on the ESP32 perform real-time abnormality classification and distance prediction.

The system operates independently without requiring continuous cloud connectivity. It also provides a Wi-Fi-based dashboard for live sensor visualization, monitoring, and analysis.

## 🎯 Objectives

- Monitor railway track vibration patterns using an MPU6050 sensor.
- Detect abnormal vibration patterns using machine learning.
- Perform on-device inference using TinyML.
- Estimate distance-related vibration characteristics.
- Generate alerts using LEDs and a buzzer.
- Provide a standalone monitoring system with optional Wi-Fi dashboard connectivity.

## 🏗️ System Architecture

```text
       MPU6050 Sensor
              |
              v
         ESP32-S3
              |
       Vibration Data
              |
              v
       Feature Extraction
              |
       +------+------+
       |             |
       v             v
  Random Forest   Random Forest
  Classifier      Regressor
       |             |
       v             v
  Abnormality     Distance
  Detection       Prediction
       |
       v
  Alert Mechanism
       |
  +----+-----+
  |    |     |
 LED Buzzer  Motor

       ESP32-S3
           |
       Wi-Fi / TCP
           |
           v
    Streamlit Dashboard
```

## 🛠️ Hardware Requirements

| Component | Purpose | Quantity |
|---|---|---:|
| ESP32-S3 N16R8 | Main microcontroller | 1 |
| MPU6050 | Vibration sensing | 1 |
| Vibration Motor Module | Vibration generation | 1 |
| Green LED | Normal status indication | 1 |
| Red LED | Abnormality indication | 1 |
| Buzzer | Audio alert | 1 |
| SPST Switch | Motor ON/OFF control | 1 |
| Resistors | Circuit connections | As required |
| External 5V Supply | Motor module power | 1 |

## 📍 Pin Configuration

| Component | ESP32-S3 GPIO |
|---|---|
| MPU6050 SDA | GPIO 8 |
| MPU6050 SCL | GPIO 9 |
| Vibration Motor Module IN | GPIO 10 |
| SPST Switch | GPIO 12 |
| Green LED | GPIO 4 |
| Red LED | GPIO 5 |
| Buzzer | GPIO 6 |

**Additional connections:**
- MPU6050 VCC → 3.3V
- MPU6050 GND → GND
- Motor module VCC → External 5V
- Motor module GND → Common GND
- SPST switch → GPIO 12 and GND
- 10 kΩ pull-up resistor → GPIO 12 and 3.3V

Ensure the ESP32 and external motor supply share a common ground.

## 🧠 Machine Learning Implementation

RailGuard AI uses two Random Forest models.

### 1. Abnormality Classification

A Random Forest Classifier identifies vibration patterns and classifies them into:

- NORMAL
- ABNORMAL

**Input Features:**
- AX RMS
- AY RMS
- AZ RMS
- Resultant RMS
- AX Peak-to-Peak
- AY Peak-to-Peak
- AZ Peak-to-Peak

### 2. Distance Prediction

A Random Forest Regressor estimates distance-related vibration characteristics using:

- AX RMS
- AY RMS
- AZ RMS

### Model Deployment

The machine learning models are trained and evaluated using Python and scikit-learn. They are converted into C++ model representations using Emlearn and deployed directly onto the ESP32-S3.

This enables local inference without requiring a separate Python inference server.

## ⚙️ Working Methodology

1. **Data Acquisition:** MPU6050 continuously captures three-axis acceleration data.
2. **Signal Processing:** Sensor readings are collected at 200 Hz and processed in 100-sample windows.
3. **Feature Extraction:** Statistical vibration features are calculated from the sensor readings.
4. **Abnormality Detection:** The onboard Random Forest Classifier predicts the vibration condition.
5. **Distance Prediction:** The regression model estimates distance-related characteristics.
6. **Alert Generation:** LEDs and buzzer indicate the detected condition.
7. **Live Monitoring:** Sensor readings and predictions are transmitted over Wi-Fi/TCP to the Streamlit dashboard.

## 🚨 Alert Mechanism

| Condition | Green LED | Red LED | Buzzer |
|---|---|---|---|
| NORMAL | ON | OFF | OFF |
| WARNING | OFF | ON | OFF |
| ABNORMAL | OFF | ON | ON |

The vibration motor module has independent ON/OFF control through the SPST switch.

## 💻 Software Requirements

- Arduino IDE
- ESP32 Arduino Core
- Python 3.x
- Streamlit
- NumPy
- Pandas
- Scikit-learn
- Joblib
- Emlearn
- Matplotlib

## 📂 Project Structure

```text
RailGuard-AI/
│
├── data/
│   └── final_experiment/
│
├── firmware/
│   ├── abnormality_model.h
│   └── distance_model.h
│
├── models/
│   ├── railguard_ai_model.pkl
│   └── railguard_abnormality_model.pkl
│
├── python/
│   ├── dashboard.py
│   ├── inspect_models.py
│   ├── export_models.py
│   └── validate_real_data.py
│
├── README.md
└── requirements.txt
```

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/RailGuard-AI.git
cd RailGuard-AI
```

### 2. Install Python Dependencies

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### 3. Upload ESP32 Firmware

1. Open the firmware sketch in Arduino IDE.
2. Place `abnormality_model.h` and `distance_model.h` alongside the `.ino` file.
3. Configure the Wi-Fi SSID and password if dashboard connectivity is required.
4. Select the appropriate ESP32-S3 board.
5. Upload the firmware.

### 4. Run the Dashboard

```bash
streamlit run python/dashboard.py
```

Connect the ESP32 and laptop to the same Wi-Fi network to enable live monitoring.

## 📊 Dashboard Features

- Live acceleration monitoring.
- Real-time vibration visualization.
- ML-based abnormality predictions.
- Distance prediction analysis.
- Statistical monitoring.
- Model information.
- Alert history.
- Live sensor data streaming over TCP.

## 🔬 Technology Stack

| Category | Technologies |
|---|---|
| Microcontroller | ESP32-S3 |
| Sensor | MPU6050 |
| Embedded Programming | C++, Arduino |
| Machine Learning | Random Forest |
| ML Deployment | Emlearn |
| Data Processing | Python, NumPy, Pandas |
| Visualization | Streamlit, Matplotlib |
| Communication | Wi-Fi, TCP/IP |

## 🔮 Future Enhancements

- Integration of more advanced vibration sensors.
- Collection of larger real-world railway vibration datasets.
- Improved abnormality detection accuracy.
- Integration of additional TinyML models.
- GPS-based location tracking.
- Long-term vibration trend analysis.
- Testing and validation on railway track environments.

## ⚠️ Disclaimer

RailGuard AI is an academic prototype developed for research and educational purposes. Its predictions have not been validated for operational railway safety or deployment on actual railway infrastructure.

## 👨‍💻 Contributors

**RailGuard AI Project Team**

- Arpan Senapati
- Ronit Pattnaik
- Shubhankar Mahanta
- Sahil Kanta Sahoo
- Dibyaprakash Kanungo
- Roshan Subudhi

## 📜 License

This project is intended for educational and research purposes. Add an appropriate open-source license before redistributing the repository.

---

**RailGuard AI — Intelligent Vibration Monitoring for Safer Railway Infrastructure.**
