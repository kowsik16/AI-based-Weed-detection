
import os
import time
import threading
import cv2

from flask import Flask, Response
from ultralytics import YOLO
from influxdb_client import InfluxDBClient, Point, WritePrecision

# ---------------- CONFIGURATION ----------------

MODEL_PATH = "weights.pt"
CAMERA_INDEX = 0
STREAM_HOST = "0.0.0.0"
STREAM_PORT = 5000

INFLUX_URL = os.getenv("INFLUXDB_URL", "http://localhost:8086")
INFLUX_TOKEN = os.getenv("INFLUXDB_TOKEN")
INFLUX_ORG = os.getenv("INFLUXDB_ORG", "Weed detection")
INFLUX_BUCKET = os.getenv("INFLUXDB_BUCKET", "dashboard_monitoring")

# ---------------- INITIALIZATION ----------------

if not INFLUX_TOKEN:
    raise ValueError("INFLUXDB_TOKEN is missing")

model = YOLO(MODEL_PATH)
app = Flask(__name__)

client = InfluxDBClient(
    url=INFLUX_URL,
    token=INFLUX_TOKEN,
    org=INFLUX_ORG
)
write_api = client.write_api()

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

latest_frame = None
frame_lock = threading.Lock()
running = True

# ---------------- VIDEO STREAM ----------------

@app.route("/")
def home():
    return """
    <html>
    <head><title>SRD Live Camera</title></head>
    <body style="background:#101827;color:white;text-align:center">
    <h2>SRD - YOLO26 Live Crop and Weed Detection</h2>
    <img src="/video_feed" width="90%">
    </body>
    </html>
    """

@app.route("/video_feed")
def video_feed():

    def generate():
        while running:
            with frame_lock:
                frame = latest_frame.copy() if latest_frame is not None else None

            if frame is None:
                time.sleep(0.05)
                continue

            success, buffer = cv2.imencode(".jpg", frame)

            if not success:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

# ---------------- YOLO DETECTION ----------------

def detection_loop():
    global latest_frame, running

    previous_time = time.time()
    last_write = time.time()

    while running:

        ret, frame = cap.read()

        if not ret:
            time.sleep(0.05)
            continue

        start = time.time()

        results = model.predict(
            frame,
            conf=0.25,
            verbose=False
        )

        result = results[0]

        crop_count = 0
        weed_count = 0
        confidences = []

        # Draw custom boxes and confidence labels
        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = str(model.names[class_id]).lower()

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                if class_name == "crop":
                    crop_count += 1
                    color = (0, 255, 0)
                    label = "Crop"

                elif class_name == "weed":
                    weed_count += 1
                    color = (0, 165, 255)
                    label = "Weed"

                else:
                    continue

                confidences.append(confidence)

                text_label = f"{label} {confidence * 100:.1f}%"

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    text_label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

        latency_ms = (time.time() - start) * 1000

        now = time.time()
        fps = 1.0 / max(now - previous_time, 0.000001)
        previous_time = now

        avg_confidence = (
            sum(confidences) / len(confidences)
            if confidences else 0
        )

        # Overlay performance information
        cv2.putText(
            frame,
            f"FPS: {fps:.1f} | Latency: {latency_ms:.1f} ms",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        with frame_lock:
            latest_frame = frame.copy()

        # Write metrics every second
        if now - last_write >= 1:

            point = (
                Point("srd_metrics")
                .tag("source", "laptop")
                .field("fps", float(fps))
                .field("latency_ms", float(latency_ms))
                .field("crop_count", crop_count)
                .field("weed_count", weed_count)
                .field("total_detections", crop_count + weed_count)
                .field("avg_confidence", float(avg_confidence))
                .time(time.time_ns(), WritePrecision.NS)
            )

            write_api.write(
                bucket=INFLUX_BUCKET,
                org=INFLUX_ORG,
                record=point
            )

            print(
                f"FPS: {fps:.1f} | "
                f"Latency: {latency_ms:.1f} ms | "
                f"Crop: {crop_count} | Weed: {weed_count}"
            )

            last_write = now

# ---------------- START SERVER ----------------

thread = threading.Thread(
    target=detection_loop,
    daemon=True
)
thread.start()

print("SRD YOLO26 camera server started")
print("Open http://127.0.0.1:5000")
print("Video endpoint: http://127.0.0.1:5000/video_feed")
print("Press CTRL+C to stop")

try:
    app.run(
        host=STREAM_HOST,
        port=STREAM_PORT,
        threaded=True,
        use_reloader=False
    )

except KeyboardInterrupt:
    print("Stopping SRD...")

finally:
    running = False
    cap.release()
    write_api.close()
    client.close()
