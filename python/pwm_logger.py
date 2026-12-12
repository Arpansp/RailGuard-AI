
import serial
import csv
import time
from datetime import datetime
from pathlib import Path

PORT = "COM6"
BAUD_RATE = 921600

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

filename = DATA_DIR / (
    f"pwm_experiment_{datetime.now():%Y%m%d_%H%M%S}.csv"
)

ser = None
samples = 0
start = time.time()

try:
    print("Connecting to ESP32...")

    ser = serial.Serial(PORT, BAUD_RATE, timeout=2)

    # Allow ESP32 to reset and begin its test sequence
    time.sleep(2)
    ser.reset_input_buffer()

    print("Connected!")
    print("Waiting for PWM experiment...")
    print("10%, 20%, 30%, 40%, 50%")
    print("")

    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "timestamp_us",
            "pwm_percent",
            "accel_x_raw",
            "accel_y_raw",
            "accel_z_raw"
        ])

        while True:
            line = ser.readline().decode(
                "utf-8", errors="ignore"
            ).strip()

            if not line:
                continue

            # Display ESP32 status messages
            if line.startswith("#"):
                print(line)

                if "TEST COMPLETE" in line:
                    break

                continue

            values = line.split(",")

            if len(values) != 5:
                continue

            try:
                timestamp, pwm, ax, ay, az = map(int, values)

                writer.writerow([
                    timestamp, pwm, ax, ay, az
                ])

                samples += 1

                if samples % 100 == 0:
                    file.flush()
                    print(
                        f"Recorded {samples} samples | "
                        f"PWM: {pwm}%"
                    )

            except ValueError:
                continue

        file.flush()

except KeyboardInterrupt:
    print("\nRecording stopped manually.")

except serial.SerialException as error:
    print("Serial connection error:", error)

finally:
    if ser is not None and ser.is_open:
        ser.close()

    print("\nExperiment summary")
    print("Total samples:", samples)
    print("Duration:", round(time.time() - start, 2), "seconds")
    print("Saved file:", filename)
