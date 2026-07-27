# Real-Time Monocular Ball Detection System

A high-performance, real-time ball detection pipeline built using Python, OpenCV, and YOLOv8. Designed to maximize both **F1 Score** and runtime **FPS** on monocular camera streams.

## Features
- **High Throughput:** Optimized with input frame scaling (`imgsz=320`) for real-time inference.
- **Robust Detection:** Tuned confidence thresholds (`conf=0.15`) to handle high-speed motion blur.
- **Fullscreen Display:** Automatic window scaling via OpenCV.

## Requirements & Setup
```bash
pip install opencv-python ultralytics torch torchvision