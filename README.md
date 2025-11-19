# YOLOv8 Self-Driving Car Traffic Signal Detection

Real-time traffic signal and sign detection system for autonomous vehicles using YOLOv8.

## 📊 Dataset

**15 Classes:**
- Traffic Lights: `Green Light`, `Red Light`
- Speed Limits: `10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120 km/h`
- Stop Sign: `Stop`

**Dataset Structure:**
```
Self-Driving Cars.v6-version-4-prescan-416x416.yolov8/
├── data.yaml          # Dataset configuration
├── train/             # Training images & labels
├── valid/             # Validation images & labels
└── test/              # Test images & labels
```

## 🚀 Complete Workflow

### Step 1: Train the Model

Train YOLOv8 on your custom traffic signal dataset:

```powershell
# Basic training (recommended to start)
python train_model.py

# Advanced options
python train_model.py --model yolov8m.pt --epochs 150 --batch 8 --img-size 416
```

**Parameters:**
- `--model`: Base model (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`, `yolov8l.pt`, `yolov8x.pt`)
  - `n` = nano (fastest, less accurate)
  - `s` = small (balanced)
  - `m` = medium (better accuracy)
  - `l` = large (high accuracy, slower)
  - `x` = extra large (best accuracy, slowest)
- `--epochs`: Training iterations (default: 100)
- `--batch`: Batch size (reduce if memory error, default: 16)
- `--img-size`: Image resolution (default: 416)
- `--device`: `0` for GPU, `cpu` for CPU only

**Training Output:**
- Best model: `runs/detect/train/weights/best.pt` ← **USE THIS**
- Last model: `runs/detect/train/weights/last.pt`
- Training plots: `runs/detect/train/` (accuracy, loss curves)

**Training Time:**
- GPU: 30-60 minutes (100 epochs)
- CPU: 4-8 hours (100 epochs)

### Step 2: Test on Webcam

After training completes, test the model on real-time camera feed:

```powershell
# Use your trained model
python webcam_detection.py --model runs/detect/train/weights/best.pt

# With options
python webcam_detection.py --model runs/detect/train/weights/best.pt --conf 0.5 --camera 0
```

**Parameters:**
- `--model`: Path to trained model (or pre-trained like `yolov8s.pt`)
- `--conf`: Confidence threshold (0.0-1.0, default: 0.25)
- `--camera`: Camera index (0=built-in, 1=external USB, etc.)
- `--save-video`: Save output video to `output.mp4`

**Example with video saving:**
```powershell
python webcam_detection.py --model runs/detect/train/weights/best.pt --save-video --conf 0.3
```

## 📋 Requirements

Install dependencies:
```powershell
pip install -r requirements.txt
```

Required packages:
- `ultralytics` - YOLOv8 framework
- `opencv-python` - Camera capture & display
- `torch` - Deep learning backend

## 🔧 Troubleshooting

### Training Issues

**Out of Memory Error:**
```powershell
python train_model.py --batch 4  # Reduce batch size
```

**No GPU Available:**
```powershell
python train_model.py --device cpu  # Use CPU (slower)
```

### Camera Issues

**Camera won't open:**
```powershell
python webcam_detection.py --camera 1  # Try different camera index
```

**Poor detection quality:**
```powershell
python webcam_detection.py --conf 0.5  # Increase confidence threshold
```

## 📈 Expected Results

After training on this dataset, the model should detect:
- ✅ Traffic lights (Green/Red) in real-time
- ✅ Speed limit signs (10-120 km/h)
- ✅ Stop signs
- ✅ Multiple objects simultaneously
- ✅ 30+ FPS on GPU, 5-10 FPS on CPU

## 🎯 Use Cases

- Autonomous vehicle navigation
- Driver assistance systems
- Traffic monitoring
- Road safety analysis
- Pedestrian crossing detection
- Speed limit enforcement

## 📝 Notes

1. **Training first is mandatory** - You need `best.pt` before testing on camera
2. **GPU recommended** - Training on CPU is very slow
3. **Image size** - 416x416 matches your dataset preprocessing
4. **Confidence threshold** - Lower = more detections, higher = only confident detections
5. **Press 'q'** - To quit webcam detection

## 🔄 Quick Start Summary

```powershell
# 1. Train model (do this FIRST)
python train_model.py

# 2. Wait for training to complete (check runs/detect/train/weights/best.pt)

# 3. Test on webcam
python webcam_detection.py --model runs/detect/train/weights/best.pt
```

---

**Dataset:** Self-Driving Cars v6 (416x416)  
**Classes:** 15 traffic signals and signs  
**Framework:** YOLOv8 (Ultralytics)
