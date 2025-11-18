# Real-Time Object Detection with YOLOv8

Modern, clean implementation of real-time object detection using Ultralytics YOLOv8 - the latest state-of-the-art computer vision model.

## Features

- ✅ **80 COCO Classes**: Detects person, car, phone, laptop, keyboard, mouse, and more
- ✅ **Real-Time Performance**: Optimized for live webcam processing
- ✅ **Office Mode**: Filter to show only office-related objects
- ✅ **FPS Tracking**: Monitor performance in real-time
- ✅ **Configurable**: Adjust confidence, camera, model size, and more

## Installation

### 1. Clone or Download Repository
```powershell
cd C:\Open-cv\Real-Time-Object-Detection-With-OpenCV
```

### 2. Create Virtual Environment (Recommended)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

**Note**: The first run will auto-download the YOLOv8 model (~6MB for nano version).

## Usage

### Basic Usage (All Objects, Default Camera)
```powershell
python real_time_object_detection.py
```

### Office Mode (Filter Office Objects Only)
```powershell
python real_time_object_detection.py --office-mode
```

### Higher Confidence Threshold
```powershell
python real_time_object_detection.py --confidence 0.5
```

### Use External Camera
```powershell
python real_time_object_detection.py --camera 1
```

### Show FPS Counter
```powershell
python real_time_object_detection.py --show-fps
```

### Use Larger/More Accurate Model
```powershell
# Available models: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
# n=fastest, x=most accurate
python real_time_object_detection.py --model yolov8m.pt
```

### Combined Example
```powershell
python real_time_object_detection.py --office-mode --camera 0 --confidence 0.3 --show-fps --width 800
```

## Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `-m, --model` | str | `yolov8n.pt` | YOLO model file (n/s/m/l/x) |
| `-c, --confidence` | float | `0.25` | Minimum confidence (0.0-1.0) |
| `--camera` | int | `0` | Camera index (0=built-in, 1+=external) |
| `--office-mode` | flag | `False` | Enable office object filtering |
| `--width` | int | `640` | Frame width in pixels |
| `--show-fps` | flag | `False` | Display FPS counter on screen |

## Office Objects Detected

When `--office-mode` is enabled, only these objects are shown:

- Person
- Phone (cell phone)
- Laptop
- Mouse
- Keyboard
- Book/Notebook
- Chair
- Sofa
- Plant (potted plant)
- Bottle
- Cup
- Monitor/TV
- Remote
- Clock
- Vase
- Scissors
- Backpack

## Controls

- **Press `q`**: Quit the application
- The window shows detections with bounding boxes and confidence scores

## Troubleshooting

### Camera Not Found
```
[ERROR] Failed to start camera
```
**Solution**: Try different camera indices:
```powershell
python real_time_object_detection.py --camera 1
python real_time_object_detection.py --camera 2
```

### YOLO Model Not Found
The model will auto-download on first run. If it fails, manually download from:
https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt

### Low FPS
**Solutions**:
- Use smaller model: `--model yolov8n.pt` (fastest)
- Reduce frame width: `--width 320`
- Increase confidence: `--confidence 0.4` (fewer boxes to draw)

### Want to Detect Pens?
⚠️ **"Pen" is NOT in COCO-80 dataset**. To detect pens:
1. Collect 300-1000 labeled pen images
2. Annotate with bounding boxes (use Roboflow or LabelImg)
3. Train custom YOLOv8 model:
   ```powershell
   yolo detect train data=data.yaml model=yolov8n.pt epochs=50
   ```
4. Use trained model: `--model runs/detect/train/weights/best.pt`

## Model Performance

| Model | Size | Speed | mAP |
|-------|------|-------|-----|
| YOLOv8n | 6.2MB | Fastest | 37.3 |
| YOLOv8s | 21.5MB | Fast | 44.9 |
| YOLOv8m | 49.7MB | Medium | 50.2 |
| YOLOv8l | 83.7MB | Slow | 52.9 |
| YOLOv8x | 130.5MB | Slowest | 53.9 |

## System Requirements

- **Python**: 3.8+ (tested on 3.12)
- **OS**: Windows, macOS, Linux
- **RAM**: 4GB minimum (8GB recommended)
- **GPU**: Optional (CPU-only works fine for webcam)

## License

This project uses:
- **Ultralytics YOLOv8**: AGPL-3.0
- **OpenCV**: Apache 2.0
- **Imutils**: MIT

## Credits

- YOLOv8 by Ultralytics: https://github.com/ultralytics/ultralytics
- Original project inspiration from MobileNet SSD implementation

---

**Made with ❤️ for real-time object detection**
