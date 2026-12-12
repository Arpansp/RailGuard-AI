
import socket
import time

ESP32_IP = "172.20.10.2"
ESP32_PORT = 5000

try:
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client.settimeout(5)
    client.connect((ESP32_IP, ESP32_PORT))

    print("Connected to RailGuard AI ESP32!")

    client.sendall(b"START\n")
    print("START command sent. Receiving data...\n")

    client.settimeout(3)

    buffer = b""
    start = time.time()

    while time.time() - start < 15:
        try:
            data = client.recv(4096)
            if not data:
                break

            buffer += data

            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                print(line.decode("utf-8", errors="replace"))

        except socket.timeout:
            continue

    client.sendall(b"STOP\n")
    client.close()

except Exception as e:
    print("Connection failed:", e)
