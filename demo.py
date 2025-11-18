"""
yolo8_webcam.py
Real-time object detection with YOLOv8 using laptop webcam.

Usage:
    python yolo8_webcam.py

Press ESC to quit.
"""

from ultralytics import YOLO
import cv2
import time
import numpy as np
import argparse
import os

def run(model_path='yolov8n.pt', source=0, conf_thresh=0.35, show_fps=True, save_output=False, output_path='output.mp4'):
    # Load model
    model = YOLO(model_path)  # model_path can be 'yolov8n.pt', 'yolov8s.pt', etc, or a custom model

    # Open webcam
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("ERROR: Could not open webcam. Try changing source index (e.g. 0 -> 1).")
        return

    # Video writer if requested
    writer = None
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Saving output to {output_path}")

    prev_time = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from webcam — exiting")
                break

            # Run inference on the single frame (ultralytics accepts numpy array)
            # We set verbose=False to avoid console spam
            results = model(frame, conf=conf_thresh, verbose=False)  # returns a list (batch) of Results

            # results is a list even for single image; take first result
            r = results[0]

            # draw boxes if any detections
            if hasattr(r, "boxes") and r.boxes is not None and len(r.boxes) > 0:
                # Extract numpy arrays from tensors (works on CPU)
                xyxy = r.boxes.xyxy.cpu().numpy()       # shape (n,4)
                confs = r.boxes.conf.cpu().numpy()      # shape (n,)
                clss = r.boxes.cls.cpu().numpy().astype(int)  # shape (n,)
                for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, clss):
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    label = model.names.get(cls, str(cls))
                    caption = f"{label} {conf:.2f}"
                    # box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    # label background
                    (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw, y1), (0, 255, 0), -1)
                    cv2.putText(frame, caption, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

            # FPS
            if show_fps:
                curr_time = time.time()
                fps = 1.0 / (curr_time - prev_time) if prev_time else 0.0
                prev_time = curr_time
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

            # Show
            cv2.imshow("YOLOv8 Webcam", frame)

            # Save frame if requested
            if writer is not None:
                writer.write(frame)

            # Exit on ESC
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="yolov8n.pt", help="YOLOv8 model path (yolov8n.pt, yolov8s.pt, custom.pt)")
    p.add_argument("--source", type=int, default=0, help="Camera source index (0 for default laptop camera)")
    p.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    p.add_argument("--no-fps", dest="show_fps", action="store_false", help="Disable FPS overlay")
    p.add_argument("--save", dest="save_output", action="store_true", help="Save annotated video to file")
    p.add_argument("--out", type=str, default="output.mp4", help="Output video filename (when --save used)")
    args = p.parse_args()

    run(model_path=args.model, source=args.source, conf_thresh=args.conf, show_fps=args.show_fps, save_output=args.save_output, output_path=args.out)
