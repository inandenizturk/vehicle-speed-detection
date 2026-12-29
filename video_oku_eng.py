import cv2
import numpy as np
from ultralytics import YOLO
import math


# ========== 1. SETUP ==========
model = YOLO("yolov8n.pt")                 # pretrained YOLOv8 nano model
cap = cv2.VideoCapture("traffic.mp4")      # open the video

fps = cap.get(cv2.CAP_PROP_FPS)            # frames per second
print("FPS:", fps)

OLCEK = 0.05          # metres per pixel (rough estimate, car length ≈ 4.5 m)
N = 10                # number of frames used for speed smoothing
MAX_SICRAMA = 50      # max allowed jump between frames (pixels)
MIN_OLCUM = 10        # min number of measurements to save a vehicle to CSV

kare_no = 0           # frame counter
izler = {}            # position history per vehicle   {id: [(x, y), ...]}
hizlar = {}           # latest speed per vehicle       {id: km/h}
hiz_gecmisi = {}      # all speed readings per vehicle {id: [km/h, ...]}

# ========== 2. MAIN LOOP ==========
while cap.isOpened():
    idler = []
    ret, frame = cap.read()
    if not ret:
        break
    kare_no += 1

    # --- YOLO detection + tracking (car, motorcycle, bus, truck) ---
    sonuclar = model.track(frame, persist=True, verbose=True, classes=[2, 3, 5, 7])

    # --- Store positions and compute speeds ---
    if sonuclar[0].boxes.id is not None:
        kutular = sonuclar[0].boxes.xywh.cpu().numpy()
        idler = sonuclar[0].boxes.id.int().cpu().tolist()

        for (x, y, w, h), arac_id in zip(kutular, idler):
            if arac_id not in izler:
                izler[arac_id] = []

            # Jump filter: a sudden large jump means an ID switch → reset the track
            if len(izler[arac_id]) > 0:
                x_onceki, y_onceki = izler[arac_id][-1]
                sicrama = math.hypot(x - x_onceki, y - y_onceki)
                if sicrama > MAX_SICRAMA:
                    izler[arac_id] = []

            izler[arac_id].append((int(x), int(y)))

            # Speed: distance between the point N frames ago and the current point
            if len(izler[arac_id]) >= N:
                x1, y1 = izler[arac_id][-N]           # point N frames ago
                x2, y2 = izler[arac_id][-1]           # current point
                d_piksel = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                gecen_sure = (N - 1) / fps            # elapsed time (s)
                v_piksel = d_piksel / gecen_sure      # pixels per second
                v_kmh = v_piksel * OLCEK * 3.6        # km/h
                hizlar[arac_id] = v_kmh

                if arac_id not in hiz_gecmisi:
                    hiz_gecmisi[arac_id] = []
                hiz_gecmisi[arac_id].append(v_kmh)

                # print(f"Frame {kare_no:4d} | Vehicle {arac_id:3d} | {v_kmh:6.1f} km/h")

    # --- Drawing ---
    frame = sonuclar[0].plot(line_width=1, font_size=0.5)   # bounding boxes

    for arac_id in idler:                         # only vehicles visible right now
        noktalar = izler[arac_id][-30:]           # last 30 points (~1 second)

        if len(noktalar) > 1:
            cizgi = np.array(noktalar, dtype=np.int32)
            cv2.polylines(frame, [cizgi], False, (0, 255, 255), 2)

        if arac_id in hizlar:
            x_son, y_son = noktalar[-1]
            cv2.putText(frame, f"{hizlar[arac_id]:.0f} km/h",
                        (x_son + 10, y_son - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.putText(frame, f"Frame: {kare_no}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

    # --- Display ---
    cv2.imshow("Traffic", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ========== 3. SAVE RESULTS ==========
with open("hizlar.csv", "w") as f:
    f.write("vehicle_id,avg_speed_kmh,num_measurements\n")
    for arac_id, hiz_listesi in hiz_gecmisi.items():
        ortalama = np.mean(hiz_listesi)
        olcum_sayisi = len(hiz_listesi)

        if olcum_sayisi < MIN_OLCUM:      # too few readings → unreliable
            continue                      # skip this vehicle

        f.write(f"{arac_id},{ortalama:.1f},{olcum_sayisi}\n")

print("Results saved to hizlar.csv")

# ========== 4. CLEANUP ==========
cap.release()
cv2.destroyAllWindows()