
import serial
import csv
import time
from datetime import datetime
from pathlib import Path

# ESP32 serial settings
PORT = "COM6"       # Change if your ESP32 uses another COM port
BAUD_RATE = 921600

# Save CSV files in the project's data folder
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

filename = DATA_DIR / (
    "baseline_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
)

ser = None
sample_count = 0
invalid_count = 0
start_time = time.time()

print("Connecting to ESP32...")

try:
    ser = serial.Serial(PORT, BAUD_RATE, timeout=2)
    time.sleep(2)
    ser.reset_input_buffer()

    print("Connected successfully!")
    print("Recording baseline vibration data.")
    print("Output:", filename)
    print("Press CTRL+C to stop.\n")

    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "timestamp_us",
            "accel_x_raw",
            "accel_y_raw",
            "accel_z_raw"
        ])

        while True:
            line = ser.readline().decode(
                "utf-8", errors="ignore"
            ).strip()

            values = line.split(",")

            if len(values) != 4:
                invalid_count += 1
                continue

            try:
                timestamp, ax, ay, az = map(int, values)

                writer.writerow([timestamp, ax, ay, az])
                sample_count += 1

                # Flush periodically to protect recorded data
                if sample_count % 500 == 0:
                    file.flush()
                    elapsed = time.time() - start_time
                    rate = sample_count / elapsed if elapsed > 0 else 0

                    print(
                        f"Samples: {sample_count} | "
                        f"Rate: {rate:.1f} samples/sec"
                    )

            except ValueError:
                invalid_count += 1

except KeyboardInterrupt:
    print("\nRecording stopped by user.")

except serial.SerialException as error:
    print("Serial connection error:", error)

finally:
    if ser is not None and ser.is_open:
        ser.close()

    elapsed = time.time() - start_time
    print("\nRecording summary")
    print("Total valid samples:", sample_count)
    print("Invalid lines:", invalid_count)
    print("Duration:", round(elapsed, 2), "seconds")
    print("CSV file:", filename)
