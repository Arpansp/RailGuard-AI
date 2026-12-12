
import serial
import csv
import time
from pathlib import Path
from datetime import datetime

# ==========================================
# RAILGUARD AI - REAL SENSOR TEST
# ==========================================

PORT = "COM6"
BAUD_RATE = 921600
TOTAL_SAMPLES = 8000

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "final_experiment"
DATA_DIR.mkdir(parents=True, exist_ok=True)

filename = DATA_DIR / (
    f"real_baseline_{datetime.now():%Y%m%d_%H%M%S}.csv"
)

print("RAILGUARD AI - REAL SENSOR TEST")
print("--------------------------------")
print(f"Port: {PORT}")
print(f"Baud rate: {BAUD_RATE}")
print("Motor must remain OFF.")
print("Connecting to ESP32...")

try:
    with serial.Serial(PORT, BAUD_RATE, timeout=2) as ser:

        time.sleep(2)
        ser.reset_input_buffer()

        print("Connected successfully!")
        print("Starting baseline experiment...")

        # Send baseline command
        ser.write(b"B\n")
        ser.flush()

        samples = 0
        start_time = time.time()

        with open(filename, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "timestamp_us",
                "distance_cm",
                "pwm_percent",
                "ax_raw",
                "ay_raw",
                "az_raw"
            ])

            while samples < TOTAL_SAMPLES:

                line = ser.readline().decode(
                    "utf-8", errors="ignore"
                ).strip()

                if not line:
                    continue

                # Ignore firmware messages and CSV header
                if line.startswith("#") or line.startswith("timestamp"):
                    print(line)
                    continue

                values = line.split(",")

                if len(values) != 6:
                    continue

                try:
                    row = [int(value) for value in values]
                except ValueError:
                    continue

                writer.writerow(row)
                samples += 1

                if samples % 1000 == 0:
                    print(
                        f"Recorded: {samples}/{TOTAL_SAMPLES}"
                    )

        duration = time.time() - start_time

        print("\nEXPERIMENT COMPLETED")
        print("--------------------")
        print(f"Samples collected: {samples}")
        print(f"Duration: {duration:.2f} seconds")
        print(f"Saved file: {filename}")

except serial.SerialException as error:
    print(f"Serial connection error: {error}")

except KeyboardInterrupt:
    print("\nRecording interrupted by user.")
