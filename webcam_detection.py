import argparse
from ultralytics import YOLO
import cv2
import os

def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Real-time Webcam Detection (Self-Driving Car Dataset)")
    parser.add_argument(
        "--model", 
        type=str, 
        default="yolov8s.pt",  # Use pre-trained YOLOv8 nano model (downloads automatically)
        help="Path to your trained best.pt file or use pre-trained model (yolov8s.pt, yolov8s.pt, etc.)"
    )
    parser.add_argument(
        "--conf", 
        type=float, 
        default=0.25, 
        help="Confidence threshold (default: 0.25 as in your notebook)"
    )
    parser.add_argument(
        "--save-video", 
        action="store_true", 
        help="Save output video (saved as output.mp4)"
    )
    parser.add_argument(
        "--camera", 
        type=int, 
        default=0, 
        help="Camera index (default: 0 for built-in camera, try 1, 2 for external cameras)"
    )
    args = parser.parse_args()

    # Check if model exists (if it's a local file)
    if not args.model.startswith("yolov8") and not os.path.exists(args.model):
        print(f"[ERROR] Model not found: {args.model}")
        print("Make sure best.pt is in the current folder or provide full path with --model path/to/best.pt")
        print("Or use a pre-trained model like: yolov8n.pt, yolov8s.pt, yolov8m.pt")
        return

    # Load your trained model
    print(f"[INFO] Loading model: {args.model}")
    if args.model.startswith("yolov8"):
        print(f"[INFO] Downloading pre-trained model (first time only)...")
    model = YOLO(args.model)
    print(f"[INFO] Model loaded successfully!")

    # Optional: save video
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter('output.mp4', fourcc, 20.0, (640, 480))
        print(f"[INFO] Video will be saved to output.mp4")

    # Open webcam (0 = default laptop camera)
    print(f"[INFO] Opening camera index {args.camera}...")
    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open webcam with index {args.camera}")
        print("[DEBUG] Available cameras to try:")
        print("  - Index 0: Built-in laptop camera")
        print("  - Index 1: External USB camera (if connected)")
        print("  - Index 2: Second external camera (if connected)")
        print("\nTry running with: python webcam_detection.py --camera 1")
        return

    # Get camera properties for debugging
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    print(f"[INFO] Camera opened successfully!")
    print(f"[DEBUG] Camera resolution: {width}x{height}")
    print(f"[DEBUG] Camera FPS: {fps}")
    print("[INFO] Press 'q' to quit.")

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"[ERROR] Failed to grab frame from camera {args.camera}")
            print("[DEBUG] This might happen if:")
            print("  - Camera is being used by another application")
            print("  - Camera disconnected")
            print("  - Wrong camera index selected")
            break

        frame_count += 1
        
        # Run inference
        results = model(frame, conf=args.conf, verbose=False)[0]

        # Draw results on frame
        annotated_frame = results.plot()
        
        # Show detection count every 30 frames
        if frame_count % 30 == 0:
            detections = len(results.boxes)
            print(f"[DEBUG] Frame {frame_count}: {detections} objects detected")

        # Optional: write to video file
        if args.save_video:
            out.write(annotated_frame)

        # Show live feed
        cv2.imshow('Self-Driving Car Object Detection - YOLOv8 (Press q to quit)', annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    if args.save_video:
        out.release()
        print(f"[INFO] Video saved to output.mp4")
    cv2.destroyAllWindows()
    print(f"[INFO] Webcam closed. Total frames processed: {frame_count}")

if __name__ == "__main__":
    main()