# SRD – YOLOv8 Weed Detection

Independent YOLOv8n implementation for the Smart Robotic Weeder project.

## Model

- Architecture: YOLOv8n
- Framework: Ultralytics
- Trained weights: `weights/yolov8n_best.pt`
- ONNX model: `weights/yolov8n_best.onnx`
- Input resolution: 640 x 640
- Classes:
  - 0: Crop
  - 1: weed

## Inference Backends

- ONNX Runtime CPU
- ONNX Runtime CUDA
- PyTorch
- TensorRT (requires a separately built compatible engine)

YOLOv8 uses its own weights directory and does not reuse YOLO26 production engines.

## Dependencies

- Python 3
- Flask
- NumPy
- OpenCV
- ONNX Runtime
- Ultralytics (PyTorch backend)
- TensorRT (TensorRT backend)

## Verification

Successfully tested inside the Jetson candidate container:

- YOLOv8 source import
- ONNX model loading
- Class mapping
- Synthetic-image inference

RealSense live detection, real-world accuracy, performance benchmarking, and TensorRT deployment remain to be validated.
