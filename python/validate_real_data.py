
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

# ============================================================
# RAILGUARD AI - REAL DATA MODEL VALIDATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "final_experiment"

SCALE = 16384.0
WINDOW_SIZE = 100
DISTANCE_WINDOW = 8000

# ---------------- LOAD MODELS ----------------

classifier_package = joblib.load(
    MODEL_DIR / "railguard_abnormality_model.pkl"
)

regressor_package = joblib.load(
    MODEL_DIR / "railguard_ai_model.pkl"
)

classifier = classifier_package["model"]
regressor = regressor_package["model"]

print("\nRAILGUARD AI - REAL DATA VALIDATION")
print("=" * 60)


# ---------------- FEATURE EXTRACTION ----------------

def extract_features(ax, ay, az):

    ax = np.asarray(ax, dtype=float)
    ay = np.asarray(ay, dtype=float)
    az = np.asarray(az, dtype=float)

    # Remove each window's mean (gravity / DC component)
    ax = ax - np.mean(ax)
    ay = ay - np.mean(ay)
    az = az - np.mean(az)

    ax_rms = np.sqrt(np.mean(ax ** 2))
    ay_rms = np.sqrt(np.mean(ay ** 2))
    az_rms = np.sqrt(np.mean(az ** 2))

    resultant_rms = np.sqrt(
        ax_rms ** 2 +
        ay_rms ** 2 +
        az_rms ** 2
    )

    ax_p2p = np.max(ax) - np.min(ax)
    ay_p2p = np.max(ay) - np.min(ay)
    az_p2p = np.max(az) - np.min(az)

    return [
        ax_rms,
        ay_rms,
        az_rms,
        resultant_rms,
        ax_p2p,
        ay_p2p,
        az_p2p
    ]


# ---------------- CLASSIFIER VALIDATION ----------------

print("\n1. ABNORMALITY CLASSIFIER")
print("-" * 60)

synthetic_path = DATA_DIR / "railguard_synthetic_abnormal.csv"

df = pd.read_csv(synthetic_path)

# Use the supplied gravity-removed vibration columns.
# These are preferable to raw accelerometer values here.
features = []

true_labels = []

for start in range(0, len(df) - WINDOW_SIZE + 1, WINDOW_SIZE):

    window = df.iloc[start:start + WINDOW_SIZE]

    x = window["ax_vibration"].to_numpy()
    y = window["ay_vibration"].to_numpy()
    z = window["az_vibration"].to_numpy()

    features.append(extract_features(x, y, z))

    # Majority label within each 100-sample window
    labels = window["anomaly_label"].astype(str)

    true_label = labels.mode().iloc[0]
    true_labels.append(true_label)

X = np.asarray(features, dtype=np.float32)

predicted_labels = classifier.predict(X)

print("Number of windows:", len(X))
print("Feature shape:", X.shape)

print("\nTrue label distribution:")
print(pd.Series(true_labels).value_counts())

print("\nPredicted label distribution:")
print(pd.Series(predicted_labels).value_counts())

print("\nClassification report:")
print(classification_report(
    true_labels,
    predicted_labels,
    labels=classifier.classes_,
    zero_division=0
))

print("Confusion matrix:")
print(confusion_matrix(
    true_labels,
    predicted_labels,
    labels=classifier.classes_
))


# ---------------- DISTANCE VALIDATION ----------------

print("\n2. DISTANCE REGRESSOR")
print("-" * 60)

distance_files = sorted(
    DATA_DIR.glob("distance_*cm_*.csv")
)

distance_results = []

baseline_path = DATA_DIR / "baseline_20261201_235045.csv"
distance_files.insert(0, baseline_path)

for path in distance_files:

    if not path.exists():
        continue

    data = pd.read_csv(path)

    if len(data) < DISTANCE_WINDOW:
        print("Insufficient samples:", path.name)
        continue

    # Use the first 8000 samples, matching the training window.
    data = data.iloc[:DISTANCE_WINDOW]

    # Convert raw MPU6050 acceleration into g.
    ax = data["ax_raw"].to_numpy(dtype=float) / SCALE
    ay = data["ay_raw"].to_numpy(dtype=float) / SCALE
    az = data["az_raw"].to_numpy(dtype=float) / SCALE

    # Remove gravity/DC offset across the complete recording.
    ax -= np.mean(ax)
    ay -= np.mean(ay)
    az -= np.mean(az)

    # Distance model feature order
    distance_features = np.array([[
        np.sqrt(np.mean(ax ** 2)),
        np.sqrt(np.mean(ay ** 2)),
        np.sqrt(np.mean(az ** 2))
    ]], dtype=np.float32)

    predicted_distance = float(
        regressor.predict(distance_features)[0]
    )

    actual_distance = float(data["distance_cm"].iloc[0])

    error = abs(predicted_distance - actual_distance)

    distance_results.append({
        "Recording": path.name,
        "Actual (cm)": actual_distance,
        "Predicted (cm)": round(predicted_distance, 3),
        "Absolute Error (cm)": round(error, 3)
    })

if distance_results:

    results_df = pd.DataFrame(distance_results)

    print(results_df.to_string(index=False))

    print("\nMean absolute error:",
          round(results_df["Absolute Error (cm)"].mean(), 3),
          "cm")

    print("Maximum absolute error:",
          round(results_df["Absolute Error (cm)"].max(), 3),
          "cm")

else:
    print("No usable distance recordings found.")


# ---------------- COMPLETION ----------------

print("\n" + "=" * 60)
print("REAL DATA VALIDATION COMPLETED")
print("=" * 60)

print("No ESP32 connection required.")
print("Original models and CSV files were not modified.")
