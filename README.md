# SRD – Smart Robotic Weeder
### AI-Based Weed Detection and Mechanical Weeding System

An AI-powered robotic weeding project designed to identify weeds in cotton fields using computer vision and support precision mechanical weed removal.

This repository contains two independent object-detection implementations:

- **YOLO26** – Existing primary implementation for the SRD application.
- **YOLOv8** – Separate alternative implementation using a custom-trained YOLOv8n model.

Both implementations are maintained independently to support model comparison, testing, and future deployment improvements.

---

## 1. Project Overview

The Smart Robotic Weeder (SRD) combines computer vision, embedded computing, camera-based image acquisition, and robotic mechanisms to identify weeds among cotton crops.

### Main Objectives

- Detect cotton crops and weeds using computer vision.
- Process live camera input.
- Distinguish crop plants from weeds.
- Provide detection information for robotic weeding operations.
- Monitor system performance and hardware health.
- Support independent testing of different YOLO architectures.

### System Architecture

```text
             RealSense D435 Camera
                      |
                      v
              Live Image Capture
                      |
             +--------+--------+
             |                 |
             v                 v
          YOLO26             YOLOv8
       Production         Alternative
       Implementation     Implementation
             |                 |
             v                 v
       Object Detection   Object Detection
             |                 |
             +--------+--------+
                      |
                      v
             Crop / Weed Results
                      |
                      v
             Detection Dashboard
                      |
                      v
             Mechanical Weeding
                 Integration
```

**Note:** YOLO26 and YOLOv8 are independent implementations. Run and evaluate them separately unless their camera, port, and hardware resource configurations have been explicitly configured for simultaneous operation.

---

## 2. Hardware Requirements

| Component | Hardware |
|---|---|
| Main computing platform | NVIDIA Jetson Orin Nano |
| Camera | Intel RealSense D435 |
| AI acceleration | NVIDIA GPU |
| Operating system | JetPack 6 |
| Camera interface | USB 3.0 |
| Robotic system | Mechanical weeding mechanism |
| Monitoring | Grafana and InfluxDB |

## 3. Software Requirements

- Ubuntu / NVIDIA JetPack 6
- Docker
- NVIDIA Container Toolkit
- Python 3
- OpenCV
- NumPy
- Flask
- Ultralytics
- ONNX Runtime
- TensorRT
- Intel RealSense SDK
- InfluxDB
- Grafana

The exact dependencies depend on the selected model backend and deployment environment.

---

## 4. Repository Structure

```text
AI-based-Weed-detection/
│
├── YOLOv8/
│   ├── README.md
│   ├── srd_web_yolov8.py
│   └── weights/
│       ├── yolov8n_best.pt
│       └── yolov8n_best.onnx
│
├── scripts/
│
├── weights.engine
├── weights.onnx
├── weights_jetson_fp16.engine
│
├── srd_web.py
├── srd_web_candidate.py
├── srd_web_yolov8_candidate.py
├── srd_web_pytorch_fallback.py
├── srd_realsense_yolo.py
├── srd_runtime.py
├── srd_system_monitor.py
│
├── Dockerfile
├── docker-compose.yml
│
├── .gitignore
└── README.md
```

*The directory listing represents the main project files; additional files may be present depending on your deployment.*

---

# 5. YOLO26 – Primary Implementation

YOLO26 is the existing primary implementation used in the Smart Robotic Weeder application.

It is maintained separately from the YOLOv8 implementation.

### Main Files

| File | Purpose |
|---|---|
| `srd_web.py` | Main YOLO26 application |
| `srd_web_candidate.py` | Candidate application |
| `weights.engine` | TensorRT engine |
| `weights_jetson_fp16.engine` | FP16 TensorRT engine |
| `weights.onnx` | ONNX model |
| `srd_runtime.py` | Shared runtime utilities |

### YOLO26 Model Backends

Depending on the application configuration, the implementation can use supported inference backends such as TensorRT or ONNX.

### Run the Existing YOLO26 Application

Navigate to the project:

```bash
cd ~/AI-based-Weed-detection
```

Check available containers:

```bash
docker ps -a
```

Inspect the YOLO26 application:

```bash
sed -n '1,200p' srd_web.py
```

If the existing YOLO26 production container is configured and available, start it using its existing deployment configuration.

For an existing container that has been stopped:

```bash
docker start srd-yolo26
```

Check its status:

```bash
docker ps
```

View application logs:

```bash
docker logs -f srd-yolo26
```

**Important:** The container name and launch configuration must match the actual deployment. Do not recreate the production container or replace its model files when testing YOLOv8.

---

# 6. YOLOv8 – Alternative Implementation

YOLOv8 is an independently maintained weed-detection implementation using a custom-trained YOLOv8n model.

It is intended for comparison, testing and alternative deployment.

### Model Information

| Parameter | Value |
|---|---|
| Architecture | YOLOv8n |
| Model variant | Nano |
| Input resolution | 640 × 640 |
| Class 0 | Crop |
| Class 1 | weed |
| PyTorch model | `yolov8n_best.pt` |
| ONNX model | `yolov8n_best.onnx` |

### YOLOv8 Directory

```text
YOLOv8/
│
├── README.md
├── srd_web_yolov8.py
│
└── weights/
    ├── yolov8n_best.pt
    └── yolov8n_best.onnx
```

### Available Backends

- ONNX Runtime CPU
- ONNX Runtime CUDA (when the required execution provider is available)
- PyTorch / Ultralytics
- TensorRT (requires a separately generated compatible engine)

### Load the YOLOv8 Model

From the project root:

```bash
cd ~/AI-based-Weed-detection
```

Check model files:

```bash
ls -lh YOLOv8/weights/
```

Test ONNX model loading inside the candidate container:

```bash
docker exec -e SRD_CANDIDATE_BACKEND=onnx_cpu \
srd-yolov8-candidate python3 -c "
import sys
sys.path.insert(0, '/workspace/SRD_Project')

from YOLOv8.srd_web_yolov8 import load_detector

detector, model_name = load_detector()

print('Model:', model_name)
print('Classes:', detector.names)

detector.close()
"
```

Expected output includes:

```text
Model: YOLOv8n (ONNX Runtime CPU)
Classes: {0: 'Crop', 1: 'weed'}
```

### Test YOLOv8 Inference

Run a synthetic-image inference test:

```bash
docker exec -e SRD_CANDIDATE_BACKEND=onnx_cpu \
srd-yolov8-candidate python3 -c "
import sys
import numpy as np

sys.path.insert(0, '/workspace/SRD_Project')

from YOLOv8.srd_web_yolov8 import load_detector

detector, model_name = load_detector()

image = np.zeros((480, 640, 3), dtype=np.uint8)
detections = detector.predict(image)

print('Inference test passed')
print('Backend:', model_name)
print('Input:', image.shape)
print('Detections:', len(detections))

detector.close()
"
```

A black synthetic image is used only to verify that inference executes. It does not measure real-world detection accuracy.

### YOLOv8 Application

The YOLOv8 application source is:

```text
YOLOv8/srd_web_yolov8.py
```

The separately deployed candidate application is:

```text
srd_web_yolov8_candidate.py
```

Before launching either application, inspect its current camera configuration, environment variables, container mounts and port settings.

Do not assume the candidate container is running the latest committed YOLOv8 source. Verify the deployed file and process first.

---

# 7. Docker Management

Docker is used to isolate the application environment and its dependencies.

### List Running Containers

```bash
docker ps
```

### List All Containers

```bash
docker ps -a
```

### View Container Logs

```bash
docker logs -f srd-yolov8-candidate
```

For YOLO26:

```bash
docker logs -f srd-yolo26
```

### Enter the YOLOv8 Candidate Container

```bash
docker exec -it srd-yolov8-candidate bash
```

### Enter the YOLO26 Container

```bash
docker exec -it srd-yolo26 bash
```

### Inspect Container Configuration

```bash
docker inspect srd-yolov8-candidate
```

### Stop a Candidate Container

```bash
docker stop srd-yolov8-candidate
```

**Warning:** Do not stop, remove or recreate the production container while it is required for robotic operation.

### Docker Compose

Inspect available services:

```bash
docker compose config --services
```

Validate configuration:

```bash
docker compose config
```

Start configured services only after reviewing the compose configuration:

```bash
docker compose up -d
```

Stop compose-managed services only when appropriate:

```bash
docker compose down
```

---

# 8. RealSense Camera

The Intel RealSense D435 camera provides live image input for object detection.

### Check USB Device Connection

```bash
lsusb
```

### Check Video Devices

```bash
ls -l /dev/video*
```

### Check RealSense Devices

If the RealSense tools are installed:

```bash
rs-enumerate-devices
```

### Camera Troubleshooting

If the camera is not detected:

1. Check the USB 3.0 connection.
2. Verify the camera is accessible from the host.
3. Check Docker device mappings.
4. Verify RealSense SDK availability.
5. Check whether another application is already using the camera.

Avoid running multiple camera applications against the same RealSense device simultaneously unless the camera-sharing setup supports it.

---

# 9. System Monitoring

System monitoring is important when deploying AI models on the Jetson Orin Nano.

### Monitor GPU and CPU Activity

```bash
tegrastats
```

### Monitor Memory

```bash
free -h
```

### Monitor CPU Processes

```bash
top
```

### Monitor GPU Temperature

```bash
for z in /sys/devices/virtual/thermal/thermal_zone*; do
    if [ "$(cat "$z/type" 2>/dev/null)" = "gpu-thermal" ]; then
        awk '{printf "GPU Temperature: %.1f°C\n", $1/1000}' "$z/temp"
    fi
done
```

### Monitor Docker Resource Usage

```bash
docker stats
```

### Monitor Application Logs

```bash
docker logs -f srd-yolov8-candidate
```

The actual metrics available depend on the running monitoring services and application configuration.

---

# 10. YOLO26 vs YOLOv8

| Feature | YOLO26 | YOLOv8 |
|---|---|---|
| Purpose | Primary implementation | Alternative implementation |
| Model | Existing YOLO26 model | Custom-trained YOLOv8n |
| Model format | Existing deployment artifacts | PT and ONNX |
| TensorRT | Existing engine files | Separate engine required |
| Implementation | Root application | Independent YOLOv8 directory |
| Model comparison | Baseline | Alternative |
| Production status | Existing primary setup | Requires further validation |

**Important:** Model architecture alone does not determine which model performs better. Compare both using the same dataset, camera conditions, input resolution and evaluation metrics.

Recommended comparison metrics:

- Precision
- Recall
- mAP50
- mAP50-95
- Inference latency
- FPS
- GPU memory usage
- CPU utilization
- Detection reliability in field conditions

---

# 11. GitHub – Clone and Update

Repository:

https://github.com/kowsik16/AI-based-Weed-detection

### Clone the Repository

```bash
git clone https://github.com/kowsik16/AI-based-Weed-detection.git
```

Navigate into the repository:

```bash
cd AI-based-Weed-detection
```

### Pull Latest Changes

```bash
git pull origin main
```

### Check Git Status

```bash
git status
```

### View Recent Commits

```bash
git log --oneline -5
```

### Add and Commit Changes

Add only the files you intend to publish:

```bash
git add <file-or-directory>
```

Commit:

```bash
git commit -m "Describe your changes"
```

Push:

```bash
git push origin main
```

Avoid `git add .` when unrelated deployment files, logs, model artifacts or local configuration files are present.

---

# 12. Troubleshooting

| Problem | Recommended Check |
|---|---|
| Container not running | `docker ps -a` |
| Container exits unexpectedly | `docker logs <container-name>` |
| Model file not found | `ls -lh YOLOv8/weights/` |
| ONNX Runtime unavailable | Check Python environment inside container |
| Camera not detected | `lsusb` and `rs-enumerate-devices` |
| Port already in use | `ss -lntp` |
| GPU memory pressure | `tegrastats` |
| High CPU utilization | `top` |
| Git push rejected | `git status` and `git pull` |
| Python import error | Verify project path and dependencies |

---

# 13. Development and Deployment Guidelines

1. Keep YOLO26 and YOLOv8 source code independent.
2. Do not replace production model files during alternative-model testing.
3. Keep trained model files in their respective directories.
4. Validate model loading before starting a live application.
5. Test with real camera images before evaluating detection accuracy.
6. Record FPS, latency, memory usage and temperatures during benchmarking.
7. Verify camera access and port availability before launching another server.
8. Keep experimental implementations separate from production deployment.
9. Do not commit credentials, access tokens, API keys or private configuration files.
10. Document changes and verification results after each deployment.

---

# 14. Current Verification Status

The following results have been verified for the YOLOv8 implementation:

| Test | Status |
|---|---|
| YOLOv8 source import | Passed |
| ONNX model loading | Passed |
| Class mapping | Passed |
| Synthetic-image inference | Passed |
| GitHub source upload | Completed |

The following still require validation:

- RealSense live detection with YOLOv8.
- Real-world crop and weed detection accuracy.
- YOLOv8 FPS and latency benchmarking.
- YOLOv8 TensorRT engine generation and deployment.
- Direct YOLO26 versus YOLOv8 benchmark under identical conditions.

These items should be marked complete only after actual testing.

---

# 15. Project Goal

The long-term objective of the Smart Robotic Weeder is to develop a reliable AI-powered agricultural robotic system that can distinguish cotton crops from weeds and support precise mechanical weed removal.

By maintaining YOLO26 and YOLOv8 independently, the project can evaluate different computer vision approaches and select the most suitable model for real-world agricultural deployment.

Project: SRD – Smart Robotic Weeder  
Application: AI-Based Weed Identification and Mechanical Weeding System  
Platform: NVIDIA Jetson Orin Nano  
Camera: Intel RealSense D435  
Repository: https://github.com/kowsik16/AI-based-Weed-detection

---

*Developed as part of the AI-based Smart Robotic Weeder project.*
