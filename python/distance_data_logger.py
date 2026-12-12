
import serial
import csv
import time
from pathlib import Path
from datetime import datetime

# ---------------- CONFIGURATION ----------------
PORT = "COM6"
BAUD_RATE = 921600
EXPECTED_SAMPLES = 8000

DATA_FOLDER = Path(r"D:\RaiGaurd_AI\data\final_experiment")
DATA_FOLDER.mkdir(parents=True, exist_ok=True)

COLUMNS = [
    "timestamp_us",
    "distance_cm",
    "pwm_percent",
    "ax_raw",
    "ay_raw",
    "az_raw"
]

EXPERIMENTS = [
    ("baseline", "B"),
    
]


def collect_experiment(ser, experiment_name, command):
    print("\n" + "=" * 50)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 50)

    input("Position the motor correctly, then press ENTER to start...")

    # Clear old serial input
    ser.reset_input_buffer()

    # Send command to ESP32
    ser.write((command + "\n").encode())
    ser.flush()

    print("\nWaiting for ESP32 recording to begin...")

    header_found = False
    rows = []

    while len(rows) < EXPECTED_SAMPLES:
        line = ser.readline().decode("utf-8", errors="ignore").strip()

        if not line:
            continue

        # Wait for CSV header
        if not header_found:
            if line.startswith("timestamp_us"):
                header_found = True
                print("Recording started!")
            continue

        # Read CSV data
        parts = line.split(",")

        if len(parts) != 6:
            continue

        try:
            values = [float(value) for value in parts]
            rows.append(values)

            if len(rows) % 1000 == 0:
                print(f"Collected: {len(rows)}/{EXPECTED_SAMPLES}")

        except ValueError:
            continue

    # Save experiment data
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{experiment_name}_{timestamp}.csv"
    filepath = DATA_FOLDER / filename

    with open(filepath, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows(rows)

    print("\nRecording completed!")
    print(f"Samples saved: {len(rows)}")
    print(f"File: {filepath}")

    # Check actual sampling interval
    if len(rows) > 1:
        intervals = [
            rows[i][0] - rows[i - 1][0]
            for i in range(1, len(rows))
        ]
        average_interval = sum(intervals) / len(intervals)

        print(f"Average interval: {average_interval:.1f} microseconds")
        if average_interval > 0:
            print(f"Approx. sampling rate: {1_000_000 / average_interval:.2f} Hz")


def main():
    print("RAILGUARD AI - DISTANCE DATA LOGGER")
    print("-----------------------------------")
    print(f"Serial Port: {PORT}")
    print(f"Baud Rate: {BAUD_RATE}")
    print(f"Expected samples per experiment: {EXPECTED_SAMPLES}")
    print(f"Save folder: {DATA_FOLDER}")

    try:
        ser = serial.Serial(
            port=PORT,
            baudrate=BAUD_RATE,
            timeout=2
        )

        # ESP32 may reset when the serial port opens
        time.sleep(3)
        ser.reset_input_buffer()

        print("\nESP32 connected successfully!")

        for experiment_name, command in EXPERIMENTS:
            collect_experiment(ser, experiment_name, command)

        print("\nALL EXPERIMENTS COMPLETED!")
        print(f"Your files are saved in:\n{DATA_FOLDER}")

        ser.close()

    except serial.SerialException as error:
        print(f"\nSerial connection error: {error}")
        print("Check COM port and close Arduino Serial Monitor.")

    except KeyboardInterrupt:
        print("\nExperiment stopped by user.")

    finally:
        if "ser" in locals() and ser.is_open:
            ser.close()


if __name__ == "__main__":
    main()
