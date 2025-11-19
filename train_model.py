"""
YOLOv8 Training Script for Self-Driving Car Traffic Signal Detection
----------------------------------------------------------------------
This script trains a YOLOv8 model on your custom dataset with 15 classes:
- Traffic Lights: Green Light, Red Light
- Speed Limits: 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120 km/h
- Stop Sign

After training, the best model will be saved as: runs/detect/train/weights/best.pt
"""

import argparse
from ultralytics import YOLO
import os
import torch

def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on Self-Driving Car Dataset")
    parser.add_argument(
        "--model", 
        type=str, 
        default="yolov8s.pt",
        help="Base model to start training from (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt)"
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=100,
        help="Number of training epochs (default: 100)"
    )
    parser.add_argument(
        "--img-size", 
        type=int, 
        default=416,
        help="Image size for training (default: 416 - matches your dataset)"
    )
    parser.add_argument(
        "--batch", 
        type=int, 
        default=16,
        help="Batch size (reduce if you get memory errors, increase for faster training)"
    )
    parser.add_argument(
        "--device", 
        type=str, 
        default=None,
        help="Device to train on: 0 for GPU, cpu for CPU (auto-detects if not specified)"
    )
    args = parser.parse_args()

    # Auto-detect device if not specified
    if args.device is None:
        if torch.cuda.is_available():
            args.device = "0"
            device_name = torch.cuda.get_device_name(0)
            print(f"[INFO] GPU detected: {device_name}")
        else:
            args.device = "cpu"
            print("[INFO] No GPU detected, using CPU (training will be slower)")
    
    # Path to your data.yaml
    data_yaml = r"Self-Driving Cars.v6-version-4-prescan-416x416.yolov8\data.yaml"
    
    if not os.path.exists(data_yaml):
        print(f"[ERROR] Dataset configuration not found: {data_yaml}")
        print("Make sure the dataset folder exists in the current directory")
        return

    print("=" * 70)
    print("YOLOv8 TRAINING - Self-Driving Car Traffic Signal Detection")
    print("=" * 70)
    print(f"[INFO] Base Model: {args.model}")
    print(f"[INFO] Dataset: {data_yaml}")
    print(f"[INFO] Epochs: {args.epochs}")
    print(f"[INFO] Image Size: {args.img_size}x{args.img_size}")
    print(f"[INFO] Batch Size: {args.batch}")
    print(f"[INFO] Device: {args.device}")
    print(f"[INFO] Classes: 15 (Traffic lights, Speed limits, Stop sign)")
    print("=" * 70)

    # Load base model
    print(f"\n[INFO] Loading base model: {args.model}")
    model = YOLO(args.model)
    print("[INFO] Model loaded successfully!")

    # Start training
    print("\n[INFO] Starting training... This may take a while!")
    print("[INFO] Training metrics will be saved to: runs/detect/train/")
    print("-" * 70)
    
    try:
        results = model.train(
            data=data_yaml,
            epochs=args.epochs,
            imgsz=args.img_size,
            batch=args.batch,
            device=args.device,
            project="runs/detect",
            name="train",
            exist_ok=True,
            patience=50,  # Early stopping patience
            save=True,
            plots=True,   # Generate training plots
            verbose=True
        )
        
        print("\n" + "=" * 70)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"[INFO] Best model saved to: runs/detect/train/weights/best.pt")
        print(f"[INFO] Last model saved to: runs/detect/train/weights/last.pt")
        print(f"[INFO] Training plots saved to: runs/detect/train/")
        print("\n[NEXT STEP] Test your model on webcam:")
        print("  python webcam_detection.py --model runs/detect/train/weights/best.pt")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n[ERROR] Training failed: {str(e)}")
        print("\nCommon issues:")
        print("  - Out of memory: Reduce --batch size (try 8 or 4)")
        print("  - No GPU: Use --device cpu (slower but works)")
        print("  - Dataset path: Check if data.yaml paths are correct")

if __name__ == "__main__":
    main()
