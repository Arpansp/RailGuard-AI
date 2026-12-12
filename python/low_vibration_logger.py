
import serial
import csv
import time
from datetime import datetime
from pathlib import Path

# ==========================================
# RAILGUARD AI - LOW VIBRATION DATA LOGGER
# ==========================================

# ESP32 serial configuration
PORT = "COM6"
BAUD_RATE = 921600

# Recording configuration
DURATION = 60
CLASS_NAME = "low_vibration"
PWM_LEVEL = 30

# CSV storage location
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Generate unique filename
filename = DATA_DIR / (
    f"{CLASS_NAME}_{datetime.now():%Y%m%d_%H%M%S}.csv"
)

ser = None
samples = 0
invalid_lines = 0
start_time = None

try:
    print("=" * 50)
    print("       RAILGUARD AI DATA LOGGER")
    print("=" * 50)

    print("\nConnecting to ESP32...")

    # Connect to ESP32
    ser = serial.Serial(
        PORT,
        BAUD_RATE,
        timeout=2
    )

    time.sleep(2)
    ser.reset_input_buffer()

    print("ESP32 connected successfully!")
    print("Dataset       :", CLASS_NAME)
    print("Motor PWM     :", PWM_LEVEL, "%")
    print("Duration      :", DURATION, "seconds")
    print("\nStarting recording...\n")

    start_time = time.monotonic()

    # Open CSV file
    with open(filename, "w", newline="") as file:

        writer = csv.writer(file)

        # CSV column headers
        writer.writerow([
            "timestamp_us",
            "pwm_percent",
            "accel_x_raw",
            "accel_y_raw",
            "accel_z_raw",
            "label"
        ])

        # Record sensor readings
        while time.monotonic() - start_time < DURATION:

            line = ser.readline().decode(
                "utf-8",
                errors="ignore"
            ).strip()

            if not line:
                continue

            values = line.split(",")

            # Check number of columns
            if len(values) != 5:
                invalid_lines += 1
                continue

            try:
                timestamp, pwm, ax, ay, az = map(
                    int, values
                )

                # Accept only the required PWM level
                if pwm != PWM_LEVEL:
                    invalid_lines += 1
                    continue

                # Save sensor readings
                writer.writerow([
                    timestamp,
                    pwm,
                    ax,
                    ay,
                    az,
                    CLASS_NAME
                ])

                samples += 1

                # Display progress every 500 samples
                if samples % 500 == 0:

                    file.flush()

                    elapsed = time.monotonic() - start_time
                    rate = samples / elapsed if elapsed > 0 else 0

                    print(
                        f"Samples: {samples} | "
                        f"Rate: {rate:.1f} samples/sec"
                    )

            except ValueError:
                invalid_lines += 1
                continue

        file.flush()

except KeyboardInterrupt:
    print("\nRecording stopped manually.")

except serial.SerialException as error:
    print("\nSerial connection error:", error)

except OSError as error:
    print("\nFile operation error:", error)

finally:

    if ser is not None and ser.is_open:
        ser.close()

    if start_time is not None:
        duration = time.monotonic() - start_time
    else:
        duration = 0

    print("\n" + "=" * 50)
    print("          RECORDING SUMMARY")
    print("=" * 50)

    print("Dataset       :", CLASS_NAME)
    print("PWM           :", PWM_LEVEL, "%")
    print("Total samples :", samples)
    print("Invalid lines :", invalid_lines)
    print("Duration      :", round(duration, 2), "seconds")
    print("Saved file    :", filename)

    if samples > 0:
        print("\nRecording saved successfully!")
    else:
        print("\nWARNING: No valid sensor readings recorded.")
