"""
Real-Time Object Detection using YOLOv8
=======================================
Modern implementation using Ultralytics YOLO (latest stable version).

Features:
- Detects 80 COCO classes (person, car, phone, laptop, keyboard, mouse, etc.)
- Real-time webcam processing with FPS tracking
- Configurable confidence threshold and camera selection
- Office mode: filter to show only office-related objects

NOTE: 'pen' is NOT a COCO class. To detect pens, you need custom training.

Usage Examples:
    # Basic usage (all objects, default camera)
    python real_time_object_detection.py

    # Office objects only, custom camera, higher confidence
    python real_time_object_detection.py --office-mode --camera 1 --confidence 0.5

    # Use larger/more accurate model
    python real_time_object_detection.py --model yolov8m.pt

    # Show FPS counter on screen
    python real_time_object_detection.py --show-fps
"""

import argparse
import time
import cv2
from imutils.video import VideoStream, FPS
from ultralytics import YOLO


# =================================================================
# CONFIGURATION: Office Object Mapping
# =================================================================
# Subset of COCO-80 classes commonly found in office environments.
# Maps YOLO class names to display-friendly labels.
OFFICE_OBJECTS = {
	"person": "Person",
	"cell phone": "Phone",
	"laptop": "Laptop",
	"mouse": "Mouse",
	"keyboard": "Keyboard",
	"book": "Book/Notebook",
	"chair": "Chair",
	"couch": "Sofa",
	"potted plant": "Plant",
	"bottle": "Bottle",
	"cup": "Cup",
	"tv": "Monitor/TV",
	"remote": "Remote",
	"clock": "Clock",
	"vase": "Vase",
	"scissors": "Scissors",
	"backpack": "Backpack",
}


# =================================================================
# ARGUMENT PARSING
# =================================================================
def parse_arguments():
	"""Parse command-line arguments for detection configuration."""
	ap = argparse.ArgumentParser(
		description="Real-time object detection with YOLOv8",
		formatter_class=argparse.ArgumentDefaultsHelpFormatter
	)
	
	ap.add_argument(
		"-m", "--model",
		default="yolov8n.pt",
		help="YOLO model file: yolov8n (fastest), yolov8s, yolov8m, yolov8l, yolov8x (most accurate)"
	)
	
	ap.add_argument(
		"-c", "--confidence",
		type=float,
		default=0.25,
		help="Minimum confidence threshold (0.0-1.0) to display detections"
	)
	
	ap.add_argument(
		"--camera",
		type=int,
		default=0,
		help="Camera device index (0=built-in webcam, 1+=external cameras)"
	)
	
	ap.add_argument(
		"--office-mode",
		action="store_true",
		help="Enable office mode: only show office-related objects from predefined list"
	)
	
	ap.add_argument(
		"--width",
		type=int,
		default=640,
		help="Frame width for processing (smaller=faster, larger=more accurate)"
	)
	
	ap.add_argument(
		"--show-fps",
		action="store_true",
		help="Display FPS counter overlay on video frame"
	)
	
	return vars(ap.parse_args())


# =================================================================
# MAIN FUNCTION
# =================================================================
def main():
	"""Main execution function for real-time object detection."""
	
	# Parse command-line arguments
	args = parse_arguments()
	
	print("=" * 70)
	print("YOLO Real-Time Object Detection")
	print("=" * 70)
	print(f"Model: {args['model']}")
	print(f"Confidence Threshold: {args['confidence']}")
	print(f"Camera Index: {args['camera']}")
	print(f"Office Mode: {'ENABLED (filtered)' if args['office_mode'] else 'DISABLED (all objects)'}")
	print(f"Frame Width: {args['width']}px")
	print("=" * 70)
	
	# =====================================================================
	# STEP 1: Load YOLO Model
	# =====================================================================
	print(f"\n[INFO] Loading YOLO model '{args['model']}'...")
	try:
		# Initialize YOLOv8 model (auto-downloads if not present)
		model = YOLO(args["model"])
		print(f"[INFO] Model loaded successfully!")
		print(f"[INFO] Total classes available: {len(model.names)}")
		
		if args["office_mode"]:
			print(f"[INFO] Office mode: filtering to {len(OFFICE_OBJECTS)} relevant classes")
		
	except Exception as e:
		print(f"[ERROR] Failed to load model: {e}")
		return
	
	# =====================================================================
	# STEP 2: Initialize Video Stream
	# =====================================================================
	print(f"\n[INFO] Starting video stream from camera {args['camera']}...")
	print("[INFO] Warming up camera (2 seconds)...")
	
	try:
		# Start threaded video stream for better performance
		vs = VideoStream(src=args["camera"]).start()
		time.sleep(2.0)  # Allow camera sensor to warm up
		print("[INFO] Camera ready!")
	except Exception as e:
		print(f"[ERROR] Failed to start camera: {e}")
		print("[TIP] Try a different --camera index (0, 1, 2...)")
		return
	
	# Initialize FPS counter to measure performance
	fps_counter = FPS().start()
	frame_count = 0
	start_time = time.time()  # Track time for FPS calculation
	
	print("\n" + "=" * 70)
	print("DETECTION ACTIVE - Press 'q' to quit")
	print("=" * 70 + "\n")
	
	# =====================================================================
	# STEP 3: Main Processing Loop
	# =====================================================================
	try:
		while True:
			# Read frame from video stream
			frame = vs.read()
			
			if frame is None:
				print("[WARNING] Failed to grab frame. Retrying...")
				continue
			
			# Resize frame for consistent processing
			original_height, original_width = frame.shape[:2]
			if original_width != args["width"]:
				scale = args["width"] / original_width
				new_height = int(original_height * scale)
				frame = cv2.resize(frame, (args["width"], new_height))
			
			frame_count += 1
			
			# =============================================================
			# STEP 4: YOLO Inference
			# =============================================================
			# Run YOLO detection on current frame
			# verbose=False suppresses per-frame console output
			results = model.predict(
				frame,
				conf=args["confidence"],
				verbose=False
			)
			
			# =============================================================
			# STEP 5: Process Detections and Draw Bounding Boxes
			# =============================================================
			for result in results:
				boxes = result.boxes
				
				if boxes is None:
					continue
				
				for box in boxes:
					# Extract class information
					cls_id = int(box.cls[0])
					class_name = model.names[cls_id]
					confidence = float(box.conf[0])
					
					# Apply office mode filter if enabled
					if args["office_mode"] and class_name not in OFFICE_OBJECTS:
						continue  # Skip non-office objects
					
					# Get display label (mapped or original)
					if args["office_mode"] and class_name in OFFICE_OBJECTS:
						display_label = OFFICE_OBJECTS[class_name]
					else:
						display_label = class_name.title()
					
					# Extract bounding box coordinates (xyxy format)
					x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
					
					# Create label text with confidence percentage
					label = f"{display_label}: {confidence * 100:.1f}%"
					
					# =====================================================
					# Draw bounding box and label
					# =====================================================
					# Choose color: Green for office objects, Orange for others
					color = (0, 255, 0) if args["office_mode"] else (255, 140, 0)
					
					# Draw rectangle around detected object
					cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
					
					# Calculate label background dimensions
					(label_width, label_height), baseline = cv2.getTextSize(
						label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
					)
					
					# Position label above box (or below if too close to top edge)
					label_y = y1 - 10 if y1 - 10 > label_height else y1 + label_height + 10
					
					# Draw filled rectangle background for label text
					cv2.rectangle(
						frame,
						(x1, label_y - label_height - baseline),
						(x1 + label_width, label_y + baseline),
						color,
						-1  # Filled rectangle
					)
					
					# Draw label text in white
					cv2.putText(
						frame,
						label,
						(x1, label_y),
						cv2.FONT_HERSHEY_SIMPLEX,
						0.5,
						(255, 255, 255),  # White text
						2
					)
			
			# =============================================================
			# STEP 6: Display FPS Counter (Optional)
			# =============================================================
			if args["show_fps"]:
				# Calculate current FPS using elapsed time
				elapsed = time.time() - start_time
				current_fps = frame_count / elapsed if elapsed > 0 else 0
				
				# Draw FPS in top-left corner
				fps_text = f"FPS: {current_fps:.1f}"
				cv2.putText(
					frame,
					fps_text,
					(10, 30),
					cv2.FONT_HERSHEY_SIMPLEX,
					0.7,
					(0, 255, 255),  # Yellow text
					2
				)
			
			# =============================================================
			# STEP 7: Display Frame
			# =============================================================
			cv2.imshow("YOLO Real-Time Object Detection", frame)
			
			# =============================================================
			# STEP 8: Handle Keyboard Input
			# =============================================================
			# Wait 1ms for key press; exit if 'q' is pressed
			key = cv2.waitKey(1) & 0xFF
			if key == ord('q'):
				print("\n[INFO] 'q' key pressed. Exiting...")
				break
			
			# Update FPS counter
			fps_counter.update()
	
	except KeyboardInterrupt:
		print("\n[INFO] Keyboard interrupt detected. Exiting...")
	
	except Exception as e:
		print(f"\n[ERROR] Unexpected error: {e}")
		import traceback
		traceback.print_exc()
	
	finally:
		# =================================================================
		# STEP 9: Cleanup and Display Statistics
		# =================================================================
		fps_counter.stop()
		
		print("\n" + "=" * 70)
		print("SESSION STATISTICS")
		print("=" * 70)
		print(f"Total Frames Processed: {frame_count}")
		print(f"Elapsed Time: {fps_counter.elapsed():.2f} seconds")
		print(f"Average FPS: {fps_counter.fps():.2f}")
		print("=" * 70)
		
		# Release resources
		cv2.destroyAllWindows()
		vs.stop()
		
		print("\n[INFO] Cleanup complete. Goodbye!")


# =================================================================
# ENTRY POINT
# =================================================================
if __name__ == "__main__":
	main()
