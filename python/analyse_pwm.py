
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Select the latest PWM experiment CSV
files = sorted(
    DATA_DIR.glob("pwm_experiment_*.csv"),
    key=lambda f: f.stat().st_mtime
)

if not files:
    raise FileNotFoundError("No PWM experiment CSV found.")

filename = files[-1]
print("Analysing:", filename.name)

df = pd.read_csv(filename)

required = [
    "pwm_percent",
    "accel_x_raw",
    "accel_y_raw",
    "accel_z_raw"
]

df = df.dropna(subset=required)

# Convert raw MPU6050 readings to g
# Accelerometer range is +/- 2g (16384 LSB/g)
for axis in ["x", "y", "z"]:
    df[f"a{axis}_g"] = df[f"accel_{axis}_raw"] / 16384.0

results = []

for pwm, group in df.groupby("pwm_percent"):

    x = group["ax_g"].to_numpy()
    y = group["ay_g"].to_numpy()
    z = group["az_g"].to_numpy()

    # Remove each axis's mean to isolate dynamic variation
    x_dynamic = x - np.mean(x)
    y_dynamic = y - np.mean(y)
    z_dynamic = z - np.mean(z)

    # Combined three-axis RMS vibration
    vibration_rms = np.sqrt(
        np.mean(
            x_dynamic**2 +
            y_dynamic**2 +
            z_dynamic**2
        )
    )

    results.append({
        "PWM (%)": pwm,
        "Samples": len(group),
        "X mean (g)": np.mean(x),
        "Y mean (g)": np.mean(y),
        "Z mean (g)": np.mean(z),
        "X std (g)": np.std(x),
        "Y std (g)": np.std(y),
        "Z std (g)": np.std(z),
        "Vibration RMS (g)": vibration_rms
    })

result_df = pd.DataFrame(results).sort_values("PWM (%)")

print("\nVibration analysis:")
print(result_df.to_string(index=False))

# Save analysis summary
summary_file = DATA_DIR / "pwm_analysis_summary.csv"
result_df.to_csv(summary_file, index=False)

# Plot PWM versus vibration RMS
plt.figure(figsize=(9, 5))

plt.plot(
    result_df["PWM (%)"],
    result_df["Vibration RMS (g)"],
    marker="o"
)

plt.xlabel("Motor PWM (%)")
plt.ylabel("Combined vibration RMS (g)")
plt.title("RailGuard AI: PWM vs Vibration Intensity")
plt.xticks([10, 20, 30, 40, 50])
plt.grid(True)

plt.tight_layout()

graph_file = DATA_DIR / "pwm_vibration_graph.png"
plt.savefig(graph_file, dpi=200)
plt.show()

print("\nAnalysis saved:")
print(summary_file)
print(graph_file)
