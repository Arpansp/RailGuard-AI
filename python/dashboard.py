
# ============================================================
# RAILGUARD AI
# Railway Track Abnormality Monitoring Dashboard
# Version 1.0
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import os
import re
import glob
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from pathlib import Path
from collections import deque

import socket

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "final_experiment"
MODEL_DIR = PROJECT_DIR / "models"

SYNTHETIC_FILE = DATA_DIR / "railguard_synthetic_abnormal.csv"

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="RailGuard AI | Track Monitoring",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data", "final_experiment")
GRAPH_DIR = os.path.join(BASE_DIR, "graphs")

DISTANCE_MODEL_PATH = os.path.join(
    MODEL_DIR, "railguard_ai_model.pkl"
)

ABNORMAL_MODEL_PATH = os.path.join(
    MODEL_DIR, "railguard_abnormality_model.pkl"
)

SYNTHETIC_DATA_PATH = os.path.join(
    DATA_DIR, "railguard_synthetic_abnormal.csv"
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0B1117;
    color: #E6EDF3;
}

[data-testid="stSidebar"] {
    background-color: #111B24;
    border-right: 1px solid #263541;
}

[data-testid="stMetric"] {
    background-color: #14212B;
    border: 1px solid #263A48;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #E6EDF3;
}

[data-testid="stMetricLabel"] {
    color: #93A4B2;
}

h1, h2, h3 {
    color: #E6EDF3;
}

p {
    color: #A9B8C5;
}

div.stButton > button {
    background-color: #159B72;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #117A5B;
    color: white;
}

.block-container {
    padding-top: 2rem;
}

hr {
    border-color: #263541;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# SESSION STATE
# ============================================================

if "alert_history" not in st.session_state:
    st.session_state.alert_history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None

if "tcp_connection" not in st.session_state:
    st.session_state.tcp_connection = None
if "tcp_running" not in st.session_state:
    st.session_state.tcp_running = False
if "tcp_buffer" not in st.session_state:
    st.session_state.tcp_buffer = b""
if "tcp_ip" not in st.session_state:
    st.session_state.tcp_ip = "172.20.10.2"
if "tcp_port" not in st.session_state:
    st.session_state.tcp_port = 5000
if "live_samples" not in st.session_state:
    st.session_state.live_samples = deque(maxlen=8000)
if "live_last_prediction" not in st.session_state:
    st.session_state.live_last_prediction = None
if "live_last_distance" not in st.session_state:
    st.session_state.live_last_distance = None
if "live_serial_error" not in st.session_state:
    st.session_state.live_serial_error = None
if "live_sent_alert" not in st.session_state:
    st.session_state.live_sent_alert = None

# ============================================================
# LOAD MACHINE LEARNING MODELS
# ============================================================

@st.cache_resource
def load_models():

    distance_package = joblib.load(DISTANCE_MODEL_PATH)
    abnormal_package = joblib.load(ABNORMAL_MODEL_PATH)

    return distance_package, abnormal_package


distance_package = None
abnormal_package = None
model_error = None

try:
    if os.path.exists(DISTANCE_MODEL_PATH) and os.path.exists(ABNORMAL_MODEL_PATH):

        distance_package, abnormal_package = load_models()

        distance_model = distance_package["model"]
        abnormal_model = abnormal_package["model"]

        distance_features = distance_package["features"]
        abnormal_features = abnormal_package["features"]

    else:
        model_error = "One or both trained model files are missing."

except Exception as e:
    model_error = str(e)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def classify_vibration(rms):

    if rms < 0.005:
        return "NORMAL"

    elif rms < 0.07:
        return "LOW VIBRATION"

    elif rms < 0.10:
        return "MODERATE VIBRATION"

    else:
        return "HIGH VIBRATION"


def predict_distance(ax, ay, az):

    input_data = pd.DataFrame(
        [[ax, ay, az]],
        columns=distance_features
    )

    prediction = distance_model.predict(input_data)[0]

    return float(prediction)


def detect_abnormality(features):

    input_data = pd.DataFrame(
        [features],
        columns=abnormal_features
    )

    prediction = abnormal_model.predict(input_data)[0]

    return prediction



def send_hardware_alert(status):
    """ESP32 firmware controls onboard alerts locally in Wi-Fi mode."""
    return False

def extract_distance(filename):

    match = re.search(r"distance_(\d+)cm", filename.lower())

    if match:
        return int(match.group(1))

    return None


def calculate_features(window):

    ax = window["ax_vibration"].to_numpy()
    ay = window["ay_vibration"].to_numpy()
    az = window["az_vibration"].to_numpy()

    features = {
        "AX_RMS": np.sqrt(np.mean(ax ** 2)),
        "AY_RMS": np.sqrt(np.mean(ay ** 2)),
        "AZ_RMS": np.sqrt(np.mean(az ** 2)),

        "AX_STD": np.std(ax),
        "AY_STD": np.std(ay),
        "AZ_STD": np.std(az),

        "AX_PeakToPeak": np.ptp(ax),
        "AY_PeakToPeak": np.ptp(ay),
        "AZ_PeakToPeak": np.ptp(az),

        "Resultant_RMS": np.sqrt(
            np.mean(ax ** 2 + ay ** 2 + az ** 2)
        )
    }

    return features


# ============================================================
# LOAD SYNTHETIC DATASET
# ============================================================

@st.cache_data
def load_synthetic_data():

    if not os.path.exists(SYNTHETIC_DATA_PATH):
        return None

    df = pd.read_csv(SYNTHETIC_DATA_PATH)

    required = [
        "timestamp_us",
        "ax_raw",
        "ay_raw",
        "az_raw",
        "anomaly_label",
        "anomaly_level"
    ]

    if not all(col in df.columns for col in required):
        return None

    for axis in ["ax", "ay", "az"]:
        df[f"{axis}_g"] = df[f"{axis}_raw"] / 16384.0

        df[f"{axis}_vibration"] = (
            df[f"{axis}_g"] - df[f"{axis}_g"].mean()
        )

    df["time_seconds"] = (
        df["timestamp_us"] - df["timestamp_us"].iloc[0]
    ) / 1_000_000

    return df


synthetic_df = load_synthetic_data()

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("""
    <h1 style='color:#35D6A0; margin-bottom:0;'>
    🚆 RAILGUARD AI
    </h1>
    <p style='font-size:11px;letter-spacing:2px;'>
    INTELLIGENT TRACK MONITORING
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Live Sensor",
            "Live Simulation",
            "Distance Analysis",
            "Statistical Monitoring",
            "Model Information",
            "Alert History"
        ]
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    if model_error is None:
        st.success("ML MODELS LOADED")
    else:
        st.error("MODEL LOADING ERROR")

    if synthetic_df is not None:
        st.success("SYNTHETIC DATA AVAILABLE")
    else:
        st.warning("SYNTHETIC DATA NOT FOUND")

    if st.session_state.tcp_connection is not None:
        st.success("ESP32 TCP CONNECTED")
    else:
        st.caption("ESP32 TCP: DISCONNECTED")

    st.caption("RailGuard AI | Prototype v1.2")

# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div style="
    background:linear-gradient(110deg,#142D26,#14212B);
    border:1px solid #285344;
    border-radius:14px;
    padding:22px 25px;
    margin-bottom:25px;
">
    <h1 style="color:#FFFFFF;margin:0;">
        RAILGUARD AI
    </h1>
    <p style="color:#A8CBBB;margin:5px 0 0 0;">
        Railway Track Abnormality Monitoring and Distance Estimation
    </p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    st.subheader("System Overview")

    if model_error:
        st.error(f"Model loading failed: {model_error}")
        st.stop()

    # Default demonstration values
    if st.session_state.latest_result is None:

        demo = {
            "AX_RMS": 0.100036,
            "AY_RMS": 0.046700,
            "AZ_RMS": 0.005058
        }

        demo_rms = np.sqrt(
            demo["AX_RMS"] ** 2 +
            demo["AY_RMS"] ** 2 +
            demo["AZ_RMS"] ** 2
        )

        st.session_state.latest_result = {
            "distance": predict_distance(
                demo["AX_RMS"],
                demo["AY_RMS"],
                demo["AZ_RMS"]
            ),
            "rms": demo_rms,
            "alert": classify_vibration(demo_rms),
            "abnormality": "DEMO DATA",
            "mode": "Demonstration"
        }

    result = st.session_state.latest_result

    status = result["abnormality"]

    st.caption(
        f"Current data source: {result.get('mode', 'Demonstration')}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "TRACK CONDITION",
        status
    )

    c2.metric(
        "ESTIMATED DISTANCE",
        f"{result['distance']:.2f} cm"
    )

    c3.metric(
        "VIBRATION RMS",
        f"{result['rms']:.4f} g"
    )

    c4.metric(
        "VIBRATION LEVEL",
        result["alert"]
    )

    st.divider()

    st.subheader("Abnormality Location")

    st.caption(
        "Approximate distance between the fixed MPU6050 sensor "
        "and the simulated vibration source."
    )

    distance = result["distance"]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=[0, 30],
        y=[0, 0],
        mode="lines",
        line=dict(color="#718096", width=12),
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=[0],
        y=[0],
        mode="markers+text",
        marker=dict(size=20, color="#22C55E"),
        text=["MPU6050"],
        textposition="top center",
        name="Sensor"
    ))

    fig.add_trace(go.Scatter(
        x=[distance],
        y=[0],
        mode="markers+text",
        marker=dict(size=20, color="#EF4444"),
        text=["Vibration Source"],
        textposition="top center",
        name="Vibration Source"
    ))

    fig.update_layout(
        height=240,
        xaxis=dict(
            title="Distance (cm)",
            range=[-2, 32],
            dtick=5
        ),
        yaxis=dict(
            visible=False,
            range=[-1, 1]
        ),
        template="plotly_dark",
        margin=dict(l=20, r=20, t=40, b=30),
        showlegend=True
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Location diagram is illustrative and uses the model's "
        "estimated distance, not a physical coordinate measurement."
    )

    st.divider()

    st.subheader("Vibration Monitoring")

    if synthetic_df is not None:

        axis_choice = st.selectbox(
            "Select acceleration axis",
            ["ax_vibration", "ay_vibration", "az_vibration"]
        )

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=synthetic_df["time_seconds"],
            y=synthetic_df[axis_choice],
            mode="lines",
            line=dict(color="#38BDF8", width=1),
            name="Vibration"
        ))

        abnormal = synthetic_df[
            synthetic_df["anomaly_label"] == "ABNORMAL"
        ]

        fig.add_trace(go.Scatter(
            x=abnormal["time_seconds"],
            y=abnormal[axis_choice],
            mode="markers",
            marker=dict(color="#EF4444", size=5),
            name="Simulated abnormal event"
        ))

        fig.update_layout(
            title="Vibration Signal Over Time",
            xaxis_title="Time (seconds)",
            yaxis_title="Acceleration fluctuation (g)",
            template="plotly_dark",
            height=380
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Place railguard_synthetic_abnormal.csv in the data folder.")

# ============================================================
# LIVE SENSOR PAGE - ESP32 WI-FI / TCP STREAM
# ESP32-S3 runs ML inference locally and sends CSV + #ML messages.
# ============================================================

elif page == "Live Sensor":

    st.subheader("Live MPU6050 Sensor Monitoring")
    st.caption("Live sensor readings and on-device ML predictions received from ESP32-S3 over Wi-Fi/TCP.")

    ip_col, port_col = st.columns([3, 1])
    with ip_col:
        esp_ip = st.text_input("ESP32 IP address", key="tcp_ip")
    with port_col:
        esp_port = st.number_input("TCP port", min_value=1, max_value=65535,
                                   value=int(st.session_state.tcp_port), step=1, key="tcp_port")

    connect_col, disconnect_col, start_col, stop_col = st.columns(4)

    with connect_col:
        if st.button("Connect ESP32", use_container_width=True,
                     disabled=st.session_state.tcp_connection is not None):
            client = None
            try:
                client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                client.settimeout(5)
                client.connect((esp_ip.strip(), int(esp_port)))
                client.setblocking(False)
                st.session_state.tcp_connection = client
                st.session_state.tcp_buffer = b""
                st.session_state.live_serial_error = None
                st.success(f"Connected to ESP32 at {esp_ip}:{int(esp_port)}")
            except Exception as exc:
                if client is not None:
                    client.close()
                st.session_state.live_serial_error = str(exc)

    with disconnect_col:
        if st.button("Disconnect", use_container_width=True,
                     disabled=st.session_state.tcp_connection is None):
            try:
                conn = st.session_state.tcp_connection
                if conn is not None:
                    if st.session_state.tcp_running:
                        conn.sendall(b"STOP\n")
                    conn.close()
            except Exception:
                pass
            st.session_state.tcp_connection = None
            st.session_state.tcp_running = False
            st.session_state.tcp_buffer = b""

    with start_col:
        if st.button("Start live stream", use_container_width=True,
                     disabled=(st.session_state.tcp_connection is None or st.session_state.tcp_running)):
            try:
                st.session_state.live_samples.clear()
                st.session_state.live_last_prediction = None
                st.session_state.live_last_distance = None
                st.session_state.tcp_buffer = b""
                st.session_state.tcp_connection.sendall(b"START\n")
                st.session_state.tcp_running = True
                st.session_state.live_serial_error = None
            except Exception as exc:
                st.session_state.live_serial_error = str(exc)

    with stop_col:
        if st.button("Stop stream", use_container_width=True,
                     disabled=(st.session_state.tcp_connection is None or not st.session_state.tcp_running)):
            try:
                st.session_state.tcp_connection.sendall(b"STOP\n")
            except Exception as exc:
                st.session_state.live_serial_error = str(exc)
            st.session_state.tcp_running = False

    if st.session_state.live_serial_error:
        st.error(f"Wi-Fi/TCP error: {st.session_state.live_serial_error}")

    if st.session_state.tcp_connection is None:
        st.info("Enter the ESP32 IP and port, then click **Connect ESP32**.")
        st.caption("Current known ESP32 IP: 172.20.10.2 | TCP port: 5000. The IP may change after reconnecting the hotspot.")
    elif not st.session_state.tcp_running:
        st.info("ESP32 connected. Click **Start live stream** to send START and receive sensor data.")

    @st.fragment(run_every="500ms")
    def render_live_sensor():
        conn = st.session_state.tcp_connection

        if conn is not None and st.session_state.tcp_running:
            try:
                for _ in range(20):
                    try:
                        chunk = conn.recv(65536)
                        if not chunk:
                            raise ConnectionError("ESP32 closed the TCP connection.")
                        st.session_state.tcp_buffer += chunk
                    except BlockingIOError:
                        break

                while b"\n" in st.session_state.tcp_buffer:
                    raw_line, st.session_state.tcp_buffer = st.session_state.tcp_buffer.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue

                    # ESP32 ML line: #ML,timestamp_ms,class,distance_cm,CLASSIFIER
                    if line.startswith("#ML,"):
                        fields = line.split(",")
                        if len(fields) >= 5:
                            try:
                                predicted_class = fields[2].strip().upper()
                                predicted_distance = float(fields[3])
                                prediction_time = datetime.now().strftime("%H:%M:%S")

                                st.session_state.live_last_prediction = {
                                    "class": predicted_class,
                                    "rms": None,
                                    "time": prediction_time,
                                    "source": fields[4].strip(),
                                }
                                if np.isfinite(predicted_distance) and predicted_distance >= 0:
                                    st.session_state.live_last_distance = predicted_distance

                                if st.session_state.get("live_history_class") != predicted_class:
                                    st.session_state.alert_history.append({
                                        "Time": prediction_time,
                                        "Distance (cm)": round(predicted_distance, 2),
                                        "RMS (g)": None,
                                        "Status": predicted_class,
                                        "Alert": "ESP32 on-device classifier",
                                    })
                                    st.session_state.live_history_class = predicted_class
                            except (ValueError, IndexError):
                                pass
                        continue

                    # CSV: timestamp_us,distance_cm,pwm_percent,ax_raw,ay_raw,az_raw
                    if line.startswith("#") or line.lower().startswith("timestamp"):
                        continue
                    fields = line.split(",")
                    if len(fields) != 6:
                        continue
                    try:
                        st.session_state.live_samples.append({
                            "timestamp_us": int(fields[0]),
                            "distance_cm": float(fields[1]),
                            "pwm_percent": int(fields[2]),
                            "ax_raw": int(fields[3]),
                            "ay_raw": int(fields[4]),
                            "az_raw": int(fields[5]),
                        })
                    except ValueError:
                        continue

            except BlockingIOError:
                pass
            except Exception as exc:
                st.session_state.live_serial_error = str(exc)
                st.session_state.tcp_running = False
                try:
                    conn.close()
                except Exception:
                    pass
                st.session_state.tcp_connection = None

        samples = list(st.session_state.live_samples)
        if not samples:
            st.info("Waiting for valid MPU6050 CSV readings...")
            prediction = st.session_state.live_last_prediction
            if prediction:
                st.metric("ESP32 ML result", prediction["class"])
            return

        live_df = pd.DataFrame(samples)
        for axis in ("ax", "ay", "az"):
            live_df[f"{axis}_g"] = live_df[f"{axis}_raw"] / 16384.0
            live_df[f"{axis}_vibration"] = live_df[f"{axis}_g"] - live_df[f"{axis}_g"].mean()

        latest = live_df.iloc[-1]
        cols = st.columns(4)
        cols[0].metric("AX (g)", f"{latest['ax_g']:.4f}")
        cols[1].metric("AY (g)", f"{latest['ay_g']:.4f}")
        cols[2].metric("AZ (g)", f"{latest['az_g']:.4f}")
        resultant = np.sqrt(
            latest["ax_vibration"]**2 +
            latest["ay_vibration"]**2 +
            latest["az_vibration"]**2
        )
        cols[3].metric("Latest vibration magnitude", f"{resultant:.5f} g")

        states = st.columns(3)
        states[0].metric("Samples received", f"{len(samples):,}")
        states[1].metric("Motor PWM", f"{int(latest['pwm_percent'])}%")
        states[2].metric("Firmware distance field", f"{latest['distance_cm']:.0f} cm")

        axis_labels = {
            "ax_vibration": "X vibration",
            "ay_vibration": "Y vibration",
            "az_vibration": "Z vibration",
        }
        chosen_axis = st.selectbox(
            "Live signal axis", list(axis_labels),
            format_func=lambda key: axis_labels[key], key="live_axis"
        )
        plot_df = live_df.tail(600).copy()
        plot_df["elapsed_seconds"] = (
            plot_df["timestamp_us"] - plot_df["timestamp_us"].iloc[0]
        ) / 1_000_000.0

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=plot_df["elapsed_seconds"], y=plot_df[chosen_axis],
            mode="lines", name=axis_labels[chosen_axis],
            line=dict(color="#38BDF8", width=1.5)
        ))
        fig.update_layout(
            title="Live MPU6050 Vibration",
            xaxis_title="Time (seconds)",
            yaxis_title="Acceleration fluctuation (g)",
            template="plotly_dark", height=350,
            margin=dict(l=20, r=20, t=45, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)

        # Display ESP32 prediction directly; laptop does not run a duplicate classifier.
        prediction = st.session_state.live_last_prediction
        if prediction:
            pred_cols = st.columns(3)
            pred_cols[0].metric("ESP32 ML abnormality result", prediction["class"])
            pred_cols[1].metric(
                "Estimated source distance",
                f"{st.session_state.live_last_distance:.2f} cm"
                if st.session_state.live_last_distance is not None else "Waiting"
            )
            pred_cols[2].metric("Last prediction", prediction["time"])
            st.caption(f"Prediction generated on ESP32 | Source: {prediction.get('source', 'CLASSIFIER')}")
            if prediction["class"] == "ABNORMAL":
                st.error("MODEL ALERT: ABNORMAL VIBRATION PATTERN DETECTED")
            elif prediction["class"] == "NORMAL":
                st.success("MODEL RESULT: NORMAL VIBRATION PATTERN")
            else:
                st.warning(f"Unrecognized prediction label: {prediction['class']}")
        else:
            st.info("Waiting for the ESP32's first #ML prediction message.")

        if st.session_state.live_last_distance is not None:
            st.metric(
                "Estimated source distance (ESP32 model)",
                f"{st.session_state.live_last_distance:.2f} cm"
            )
            st.caption("Model estimate, not a physical coordinate measurement.")

    render_live_sensor()

# ============================================================
# LIVE SIMULATION PAGE
# ============================================================

elif page == "Live Simulation":

    st.subheader("Vibration Simulation")

    if model_error:
        st.error(model_error)
        st.stop()

    st.info(
        "Simulation mode uses manually supplied vibration features. "
        "It is not a live MPU6050 connection."
    )

    with st.form("simulation_form"):

        st.markdown("### Three-axis vibration RMS")

        ax = st.number_input(
            "AX_RMS (g)",
            min_value=0.0,
            max_value=2.0,
            value=0.100036,
            format="%.6f"
        )

        ay = st.number_input(
            "AY_RMS (g)",
            min_value=0.0,
            max_value=2.0,
            value=0.046700,
            format="%.6f"
        )

        az = st.number_input(
            "AZ_RMS (g)",
            min_value=0.0,
            max_value=2.0,
            value=0.005058,
            format="%.6f"
        )

        st.markdown("### Additional abnormality features")

        ax_ptp = st.number_input(
            "AX Peak-to-Peak",
            min_value=0.0,
            value=0.312988,
            format="%.6f"
        )

        ay_ptp = st.number_input(
            "AY Peak-to-Peak",
            min_value=0.0,
            value=0.166504,
            format="%.6f"
        )

        az_ptp = st.number_input(
            "AZ Peak-to-Peak",
            min_value=0.0,
            value=0.053833,
            format="%.6f"
        )

        run_prediction = st.form_submit_button(
            "RUN RAILGUARD AI ANALYSIS",
            use_container_width=True
        )

    if run_prediction:

        resultant = np.sqrt(ax**2 + ay**2 + az**2)

        distance = predict_distance(ax, ay, az)

        abnormal_input = {
            "AX_RMS": ax,
            "AY_RMS": ay,
            "AZ_RMS": az,
            "Resultant_RMS": resultant,
            "AX_PeakToPeak": ax_ptp,
            "AY_PeakToPeak": ay_ptp,
            "AZ_PeakToPeak": az_ptp
        }

        abnormality = detect_abnormality(abnormal_input)

        alert = classify_vibration(resultant)

        result = {
            "distance": distance,
            "rms": resultant,
            "alert": alert,
            "abnormality": abnormality,
            "mode": "Manual simulation"
        }

        st.session_state.latest_result = result

        st.session_state.alert_history.append({
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Distance (cm)": round(distance, 2),
            "RMS (g)": round(resultant, 5),
            "Status": abnormality,
            "Alert": alert
        })

        st.success("Prediction completed!")

        st.metric(
            "Estimated Distance",
            f"{distance:.2f} cm"
        )

        st.metric(
            "Resultant RMS",
            f"{resultant:.5f} g"
        )

        if abnormality == "ABNORMAL":
            st.error("TRACK ABNORMALITY DETECTED")
        else:
            st.success("NORMAL VIBRATION PATTERN")

        st.write("Vibration category:", alert)

# ============================================================
# DISTANCE ANALYSIS PAGE
# ============================================================

elif page == "Distance Analysis":

    st.subheader("Distance Estimation Analysis")

    distance_files = glob.glob(
        os.path.join(DATA_DIR, "distance_*cm_*.csv")
    )

    if distance_files:

        records = []

        for path in distance_files:

            try:
                df = pd.read_csv(path)

                required = [
                    "ax_raw", "ay_raw", "az_raw"
                ]

                if not all(col in df.columns for col in required):
                    continue

                distance = extract_distance(os.path.basename(path))

                if distance is None:
                    continue

                ax = df["ax_raw"].to_numpy() / 16384.0
                ay = df["ay_raw"].to_numpy() / 16384.0
                az = df["az_raw"].to_numpy() / 16384.0

                ax = ax - np.mean(ax)
                ay = ay - np.mean(ay)
                az = az - np.mean(az)

                records.append({
                    "Distance": distance,
                    "AX_RMS": np.sqrt(np.mean(ax**2)),
                    "AY_RMS": np.sqrt(np.mean(ay**2)),
                    "AZ_RMS": np.sqrt(np.mean(az**2))
                })

            except Exception:
                continue

        if records:

            distance_df = pd.DataFrame(records).sort_values("Distance")

            distance_df["Resultant_RMS"] = np.sqrt(
                distance_df["AX_RMS"]**2 +
                distance_df["AY_RMS"]**2 +
                distance_df["AZ_RMS"]**2
            )

            st.markdown("### Calibration dataset")

            st.dataframe(
                distance_df,
                use_container_width=True,
                hide_index=True
            )

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=distance_df["Distance"],
                y=distance_df["Resultant_RMS"],
                mode="lines+markers",
                name="Measured vibration",
                line=dict(color="#38BDF8", width=3)
            ))

            fig.update_layout(
                title="Distance vs Vibration Intensity",
                xaxis_title="Distance (cm)",
                yaxis_title="Resultant RMS (g)",
                template="plotly_dark",
                height=420
            )

            st.plotly_chart(fig, use_container_width=True)

            if model_error is None:

                distance_df["Predicted_Distance"] = distance_model.predict(
                    distance_df[
                        ["AX_RMS", "AY_RMS", "AZ_RMS"]
                    ]
                )

                st.markdown("### Actual vs Predicted Distance")

                fig = go.Figure()

                fig.add_trace(go.Scatter(
                    x=distance_df["Distance"],
                    y=distance_df["Predicted_Distance"],
                    mode="markers+lines",
                    name="Predicted"
                ))

                fig.add_trace(go.Scatter(
                    x=[5, 30],
                    y=[5, 30],
                    mode="lines",
                    line=dict(dash="dash", color="red"),
                    name="Ideal prediction"
                ))

                fig.update_layout(
                    xaxis_title="Actual distance (cm)",
                    yaxis_title="Predicted distance (cm)",
                    template="plotly_dark",
                    height=400
                )

                st.plotly_chart(fig, use_container_width=True)

        else:
            st.warning("No valid distance CSV files found.")

    else:
        st.warning(
            "Place your distance CSV files inside the data folder."
        )

# ============================================================
# STATISTICAL MONITORING PAGE
# ============================================================

elif page == "Statistical Monitoring":

    st.subheader("PCA Statistical Process Monitoring")

    if synthetic_df is None:
        st.warning(
            "Synthetic abnormal dataset not found in the data folder."
        )
        st.stop()

    with st.spinner("Calculating PCA monitoring statistics..."):

        # Build 0.5-second windows
        window_size = 100

        feature_rows = []

        for start in range(
            0,
            len(synthetic_df) - window_size + 1,
            window_size
        ):

            window = synthetic_df.iloc[
                start:start + window_size
            ]

            features = calculate_features(window)

            features["Time"] = start / 200.0

            feature_rows.append(features)

        pca_df = pd.DataFrame(feature_rows)

        pca_features = [
            "AX_RMS",
            "AY_RMS",
            "AZ_RMS",
            "AX_PeakToPeak",
            "AY_PeakToPeak",
            "AZ_PeakToPeak"
        ]

        normal_mask = (
            synthetic_df["anomaly_label"].values
        )

        window_labels = []

        for start in range(
            0,
            len(synthetic_df) - window_size + 1,
            window_size
        ):

            labels = synthetic_df.iloc[
                start:start + window_size
            ]["anomaly_label"]

            window_labels.append(
                "ABNORMAL" if (labels == "ABNORMAL").any()
                else "NORMAL"
            )

        pca_df["Label"] = window_labels

        X_normal = pca_df.loc[
            pca_df["Label"] == "NORMAL",
            pca_features
        ].values

        X_all = pca_df[pca_features].values

        scaler = StandardScaler()

        X_normal_scaled = scaler.fit_transform(X_normal)
        X_all_scaled = scaler.transform(X_all)

        pca = PCA(n_components=0.95)
        pca.fit(X_normal_scaled)

        normal_scores = pca.transform(X_normal_scaled)
        all_scores = pca.transform(X_all_scaled)

        variance = np.maximum(
            np.var(normal_scores, axis=0, ddof=1),
            1e-12
        )

        t2_normal = np.sum(
            normal_scores**2 / variance,
            axis=1
        )

        t2_all = np.sum(
            all_scores**2 / variance,
            axis=1
        )

        normal_reconstruction = pca.inverse_transform(
            normal_scores
        )

        all_reconstruction = pca.inverse_transform(
            all_scores
        )

        q_normal = np.sum(
            (X_normal_scaled - normal_reconstruction)**2,
            axis=1
        )

        q_all = np.sum(
            (X_all_scaled - all_reconstruction)**2,
            axis=1
        )

        t2_limit = np.percentile(t2_normal, 99)
        q_limit = np.percentile(q_normal, 99)

        pca_df["T2"] = t2_all
        pca_df["Q"] = q_all

        pca_df["T2_Alarm"] = t2_all > t2_limit
        pca_df["Q_Alarm"] = q_all > q_limit

    st.caption(
        f"PCA components: {pca.n_components_} | "
        f"Variance retained: "
        f"{pca.explained_variance_ratio_.sum()*100:.2f}%"
    )

    st.metric("T² Control Limit", f"{t2_limit:.4f}")
    st.metric("Q Control Limit", f"{q_limit:.4f}")

    # T2 chart
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=pca_df["Time"],
        y=pca_df["T2"],
        mode="lines",
        name="Hotelling T²",
        line=dict(color="#38BDF8")
    ))

    fig.add_hline(
        y=t2_limit,
        line_dash="dash",
        line_color="red",
        annotation_text="T² Control Limit"
    )

    fig.add_trace(go.Scatter(
        x=pca_df.loc[pca_df["T2_Alarm"], "Time"],
        y=pca_df.loc[pca_df["T2_Alarm"], "T2"],
        mode="markers",
        marker=dict(color="red", size=9),
        name="T² Alarm"
    ))

    fig.update_layout(
        title="Hotelling's T² Control Chart",
        xaxis_title="Time (seconds)",
        yaxis_title="T² Statistic",
        template="plotly_dark",
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

    # Q chart
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=pca_df["Time"],
        y=pca_df["Q"],
        mode="lines",
        name="Q Statistic",
        line=dict(color="#22C55E")
    ))

    fig.add_hline(
        y=q_limit,
        line_dash="dash",
        line_color="red",
        annotation_text="Q Control Limit"
    )

    fig.add_trace(go.Scatter(
        x=pca_df.loc[pca_df["Q_Alarm"], "Time"],
        y=pca_df.loc[pca_df["Q_Alarm"], "Q"],
        mode="markers",
        marker=dict(color="red", size=9),
        name="Q Alarm"
    ))

    fig.update_layout(
        title="Q Statistic Control Chart",
        xaxis_title="Time (seconds)",
        yaxis_title="Q Statistic",
        template="plotly_dark",
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Control limits are preliminary empirical limits "
        "calculated from the normal windows of the synthetic dataset."
    )

# ============================================================
# MODEL INFORMATION PAGE
# ============================================================

elif page == "Model Information":

    st.subheader("Machine Learning Model Information")

    if model_error:
        st.error(model_error)
        st.stop()

    st.markdown("### Model 1 - Distance Estimation")

    st.write("Algorithm: Random Forest Regressor")
    st.write("Number of estimators: 100")
    st.write("Maximum depth: 3")

    st.write("Input features:")
    st.code(str(distance_features))

    importance = distance_model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": distance_features,
        "Importance": importance
    }).sort_values("Importance", ascending=True)

    fig = go.Figure(go.Bar(
        x=importance_df["Importance"],
        y=importance_df["Feature"],
        orientation="h",
        marker_color="#38BDF8"
    ))

    fig.update_layout(
        title="Distance Model Feature Importance",
        template="plotly_dark",
        height=350
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.markdown("### Model 2 - Abnormality Detection")

    st.write("Algorithm: Random Forest Classifier")
    st.write("Number of estimators: 100")
    st.write("Maximum depth: 4")
    st.write("Class balancing: Enabled")

    st.write("Input features:")
    st.code(str(abnormal_features))

    st.write(
        "Output classes:",
        abnormal_model.classes_.tolist()
    )

    st.divider()

    st.markdown("### Stored model information")

    st.json({
        "Distance model": distance_package.get("model_name"),
        "Abnormality model": abnormal_package.get("model_name"),
        "Sensor": distance_package.get("sensor"),
        "Sampling rate": distance_package.get("sampling_rate"),
        "Abnormality window size": abnormal_package.get("window_size")
    })

# ============================================================
# ALERT HISTORY PAGE
# ============================================================

elif page == "Alert History":

    st.subheader("Abnormality Alert History")

    if st.session_state.alert_history:

        history_df = pd.DataFrame(
            st.session_state.alert_history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(index=False)

        st.download_button(
            "Download Alert History",
            data=csv,
            file_name="railguard_alert_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Alert History"):
            st.session_state.alert_history = []
            st.rerun()

    else:

        st.info(
            "No alerts recorded in this dashboard session yet. "
            "Run a simulation to generate an event."
        )

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown("""
<div style="text-align:center;padding:12px;">
    <p style="color:#647887;font-size:12px;">
        RAILGUARD AI | Vibration-Based Railway Track Monitoring
    </p>
    <p style="color:#647887;font-size:10px;">
        Academic Prototype | ESP32-S3 | MPU6050 | Machine Learning
    </p>
</div>
""", unsafe_allow_html=True)
