import cv2
import numpy as np
from ultralytics import YOLO
import math


# ========== 1. SETUP ==========
model = YOLO("yolov8n.pt")                 # pretrained YOLOv8 nano model
cap = cv2.VideoCapture("traffic.mp4")      # open the video

fps = cap.get(cv2.CAP_PROP_FPS)            # frames per second
print("FPS:", fps)

SCALE = 0.05          # metres per pixel (rough estimate, car length ≈ 4.5 m)
N = 10                # number of frames used for speed smoothing
MAX_JUMP = 50         # max allowed jump between frames (pixels)
MIN_READINGS = 10     # min number of readings to save a vehicle to CSV

frame_no = 0          # frame counter
tracks = {}           # position history per vehicle   {id: [(x, y), ...]}
speeds = {}           # latest speed per vehicle       {id: km/h}
speed_history = {}    # all speed readings per vehicle {id: [km/h, ...]}

# ========== 2. MAIN LOOP ==========
while cap.isOpened():
    ids = []
    ret, frame = cap.read()
    if not ret:
        break
    frame_no += 1

    # --- YOLO detection + tracking (car, motorcycle, bus, truck) ---
    results = model.track(frame, persist=True, verbose=True, classes=[2, 3, 5, 7])

    # --- Store positions and compute speeds ---
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xywh.cpu().numpy()
        ids = results[0].boxes.id.int().cpu().tolist()

        for (x, y, w, h), vehicle_id in zip(boxes, ids):
            if vehicle_id not in tracks:
                tracks[vehicle_id] = []

            # Jump filter: a sudden large jump means an ID switch → reset the track
            if len(tracks[vehicle_id]) > 0:
                x_prev, y_prev = tracks[vehicle_id][-1]
                jump = math.hypot(x - x_prev, y - y_prev)
                if jump > MAX_JUMP:
                    tracks[vehicle_id] = []

            tracks[vehicle_id].append((int(x), int(y)))

            # Speed: distance between the point N frames ago and the current point
            if len(tracks[vehicle_id]) >= N:
                x1, y1 = tracks[vehicle_id][-N]       # point N frames ago
                x2, y2 = tracks[vehicle_id][-1]       # current point
                d_pixels = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                elapsed = (N - 1) / fps               # elapsed time (s)
                v_pixels = d_pixels / elapsed         # pixels per second
                v_kmh = v_pixels * SCALE * 3.6        # km/h
                speeds[vehicle_id] = v_kmh

                if vehicle_id not in speed_history:
                    speed_history[vehicle_id] = []
                speed_history[vehicle_id].append(v_kmh)

                # print(f"Frame {frame_no:4d} | Vehicle {vehicle_id:3d} | {v_kmh:6.1f} km/h")

    # --- Drawing ---
    frame = results[0].plot(line_width=1, font_size=0.5)    # bounding boxes

    for vehicle_id in ids:                        # only vehicles visible right now
        points = tracks[vehicle_id][-30:]         # last 30 points (~1 second)

        if len(points) > 1:
            line = np.array(points, dtype=np.int32)
            cv2.polylines(frame, [line], False, (0, 255, 255), 2)

        if vehicle_id in speeds:
            x_last, y_last = points[-1]
            cv2.putText(frame, f"{speeds[vehicle_id]:.0f} km/h",
                        (x_last + 10, y_last - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.putText(frame, f"Frame: {frame_no}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

    # --- Display ---
    cv2.imshow("Traffic", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ========== 3. SAVE RESULTS ==========
with open("speeds.csv", "w") as f:
    f.write("vehicle_id,avg_speed_kmh,num_readings\n")
    for vehicle_id, speed_list in speed_history.items():
        avg = np.mean(speed_list)
        n_readings = len(speed_list)

        if n_readings < MIN_READINGS:     # too few readings → unreliable
            continue                      # skip this vehicle

        f.write(f"{vehicle_id},{avg:.1f},{n_readings}\n")

print("Results saved to speeds.csv")

# ========== 4. CLEANUP ==========
cap.release()
cv2.destroyAllWindows()
