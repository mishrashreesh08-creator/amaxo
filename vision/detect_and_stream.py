import argparse
import random
import time
import cv2
import numpy as np
import requests

# Change only this one URL when you deploy the backend to Render later
API_URL = "http://localhost:4000/api/detections"

# Real Bengaluru study-area coordinates (around 23rd Cross Road & RNSIT / RR Nagar)
DEMO_ROUTES = [
    ("23rd Cross Road, Bengaluru", 12.9006, 77.5176, 12.9038, 77.5214),
    ("Channasandra Main Road, Bengaluru", 12.9022, 77.5186, 12.9056, 77.5152),
    ("Uttarahalli Main Road, Bengaluru", 12.9060, 77.5230, 12.9095, 77.5275),
]


def classify_severity(bbox_area_ratio: float):
    """Map pothole bounding-box ratio to severity and simulated MPU-6050 Z-axis spike (in g)."""
    if bbox_area_ratio >= 0.08:
        return "HIGH", round(random.uniform(2.5, 3.4), 2)
    elif bbox_area_ratio >= 0.03:
        return "MEDIUM", round(random.uniform(1.8, 2.4), 2)
    else:
        return "LOW", round(random.uniform(1.3, 1.7), 2)


def interpolate_gps(step_idx: int, total_steps: int, route):
    """Smoothly interpolate GPS coordinates along a Bengaluru road segment."""
    road_name, lat1, lng1, lat2, lng2 = route
    t = step_idx / max(1, total_steps - 1)
    lat = round(lat1 + (lat2 - lat1) * t + random.uniform(-0.00015, 0.00015), 6)
    lng = round(lng1 + (lng2 - lng1) * t + random.uniform(-0.00015, 0.00015), 6)
    return road_name, lat, lng


def send_detection(frame, lat, lng, road_name, severity, confidence, bbox_area_ratio, accel_z):
    """Encode frame to JPEG and POST telemetry + image to Node.js backend."""
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        print("[WARN] Failed to encode frame")
        return

    payload = {
        "lat": str(lat),
        "lng": str(lng),
        "road_name": road_name,
        "severity": severity,
        "confidence": str(round(confidence, 3)),
        "bbox_area_ratio": str(round(bbox_area_ratio, 4)),
        "accel_z": str(accel_z),
    }
    files = {"image": ("detection.jpg", buffer.tobytes(), "image/jpeg")}

    try:
        res = requests.post(API_URL, data=payload, files=files, timeout=15)
        if res.status_code == 201:
            data = res.json().get("detection", {})
            print(f"[OK] Logged ID={data.get('id')} | {severity} | {road_name} ({lat}, {lng}) | Accel={accel_z}g")
        else:
            print(f"[ERR] {res.status_code}: {res.text}")
    except requests.RequestException as e:
        print(f"[ERR] Could not reach backend at {API_URL}: {e}")


def run_demo_mode(count: int = 8):
    """Generate synthetic annotated road snapshots and stream realistic Bengaluru detections."""
    print(f"Running --demo mode: streaming {count} simulated detections to {API_URL}...")
    for i in range(count):
        route = DEMO_ROUTES[i % len(DEMO_ROUTES)]
        road_name, lat, lng = interpolate_gps(i, count, route)

        bbox_ratio = random.choice([0.02, 0.05, 0.11, 0.14])
        severity, accel_z = classify_severity(bbox_ratio)
        confidence = round(random.uniform(0.76, 0.96), 2)

        # Create a clean synthetic road frame with a drawn detection box
        frame = np.full((360, 640, 3), 55, dtype=np.uint8)
        cv2.line(frame, (320, 0), (320, 360), (200, 200, 200), 2)
        color = (0, 0, 255) if severity == "HIGH" else (0, 165, 255) if severity == "MEDIUM" else (0, 220, 0)
        cv2.ellipse(frame, (340, 210), (75, 40), 0, 0, 360, (25, 25, 25), -1)
        cv2.rectangle(frame, (255, 160), (425, 260), color, 3)
        cv2.putText(
            frame,
            f"Pothole {severity} ({confidence:.2f}) | MPU: {accel_z}g",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"{road_name} | {lat}, {lng}",
            (20, 335),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 220),
            1,
        )

        send_detection(frame, lat, lng, road_name, severity, confidence, bbox_ratio, accel_z)
        time.sleep(0.8)

    print("Demo stream complete! Refresh your backend or Streamlit dashboard.")


def run_yolo_mode(video_source, model_path: str, road_idx: int = 0, conf_thresh: float = 0.4):
    """Run YOLOv8 inference on a road video or webcam and stream detections live."""
    from ultralytics import YOLO

    print(f"Loading YOLO model: {model_path}")
    model = YOLO(model_path)

    source = int(video_source) if str(video_source).isdigit() else video_source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERR] Could not open video source: {video_source}")
        return

    route = DEMO_ROUTES[road_idx % len(DEMO_ROUTES)]
    last_sent_time = 0.0
    cooldown_sec = 2.0  # Prevent logging the exact same pothole 30 times/second
    step_idx = 0
    total_steps = 40

    print("Streaming live detections... Press 'q' in the video window to stop.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        frame_area = max(1, h * w)
        results = model(frame, conf=conf_thresh, verbose=False)
        annotated = results[0].plot()

        boxes = results[0].boxes
        now = time.time()

        if boxes is not None and len(boxes) > 0 and (now - last_sent_time) >= cooldown_sec:
            # Pick the largest/most severe detection in the current frame
            best_box = max(
                boxes,
                key=lambda b: float((b.xyxy[0][2] - b.xyxy[0][0]) * (b.xyxy[0][3] - b.xyxy[0][1])),
            )
            x1, y1, x2, y2 = best_box.xyxy[0].tolist()
            box_area = max(1.0, (x2 - x1) * (y2 - y1))
            bbox_ratio = box_area / frame_area
            conf = float(best_box.conf[0])

            severity, accel_z = classify_severity(bbox_ratio)
            road_name, lat, lng = interpolate_gps(step_idx % total_steps, total_steps, route)
            step_idx += 1

            cv2.putText(
                annotated,
                f"MPU-6050: {accel_z}g | {severity} | GPS: {lat},{lng}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            send_detection(annotated, lat, lng, road_name, severity, conf, bbox_ratio, accel_z)
            last_sent_time = now

        cv2.imshow("Team Rocket - Smart Pothole Detector (Press Q to quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 Pothole Detector & Telemetry Simulator")
    parser.add_argument("--demo", action="store_true", help="Stream 8 simulated Bengaluru detections immediately")
    parser.add_argument("--video", type=str, default="sample_road.mp4", help="Path to road video or 0 for webcam")
    parser.add_argument("--model", type=str, default="pothole_best.pt", help="Path to YOLOv8 .pt weights")
    parser.add_argument("--conf", type=float, default=0.4, help="Detection confidence threshold")
    args = parser.parse_args()

    if args.demo:
        run_demo_mode(count=8)
    else:
        run_yolo_mode(args.video, args.model, conf_thresh=args.conf)