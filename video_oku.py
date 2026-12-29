import cv2
import numpy as np
from ultralytics import YOLO
import math


# ========== 1. HAZIRLIK ==========
model = YOLO("yolov8n.pt")                 # yapay zekâ modeli
cap = cv2.VideoCapture("traffic.mp4")      # videoyu aç

fps = cap.get(cv2.CAP_PROP_FPS)            # saniyedeki kare sayısı
print("FPS:", fps)

OLCEK = 0.05          # 1 piksel kaç metre (tahmini)
N = 10                # hız kaç kare üzerinden ölçülsün (yumuşatma)
MAX_SICRAMA = 50      # tek karede izin verilen en büyük sıçrama (piksel)
MIN_OLCUM = 10        # CSV'ye yazılması için gereken en az ölçüm sayısı

kare_no = 0           # kare sayacı
izler = {}            # her arabanın konum geçmişi   {id: [(x, y), ...]}
hizlar = {}           # her arabanın SON hızı        {id: km/h}
hiz_gecmisi = {}      # her arabanın TÜM hızları     {id: [km/h, ...]}

# ========== 2. ANA DÖNGÜ ==========
while cap.isOpened():
    idler = []
    ret, frame = cap.read()
    if not ret:
        break
    kare_no += 1

    # --- YOLO: tespit + takip (sadece araba, motor, otobüs, kamyon) ---
    sonuclar = model.track(frame, persist=True, verbose=True, classes=[2, 3, 5, 7])

    # --- Konumları kaydet ve hızı hesapla ---
    if sonuclar[0].boxes.id is not None:
        kutular = sonuclar[0].boxes.xywh.cpu().numpy()
        idler = sonuclar[0].boxes.id.int().cpu().tolist()

        for (x, y, w, h), arac_id in zip(kutular, idler):
            if arac_id not in izler:
                izler[arac_id] = []

            # Sıçrama filtresi: ani büyük zıplama = ID karışması → izi sıfırla
            if len(izler[arac_id]) > 0:
                x_onceki, y_onceki = izler[arac_id][-1]
                sicrama = math.hypot(x - x_onceki, y - y_onceki)
                if sicrama > MAX_SICRAMA:
                    izler[arac_id] = []

            izler[arac_id].append((int(x), int(y)))

            # Hız: N kare önceki nokta ile şimdiki nokta arası
            if len(izler[arac_id]) >= N:
                x1, y1 = izler[arac_id][-N]           # N önceki nokta
                x2, y2 = izler[arac_id][-1]           # şimdiki nokta
                d_piksel = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                gecen_sure = (N - 1) / fps            # saniye
                v_piksel = d_piksel / gecen_sure      # piksel/saniye
                v_kmh = v_piksel * OLCEK * 3.6        # km/h
                hizlar[arac_id] = v_kmh

                if arac_id not in hiz_gecmisi:
                    hiz_gecmisi[arac_id] = []
                hiz_gecmisi[arac_id].append(v_kmh)

                # print(f"Kare {kare_no:4d} | Araç {arac_id:3d} | {v_kmh:6.1f} km/h")

    # --- Çizim ---
    frame = sonuclar[0].plot(line_width=1, font_size=0.5)   # kutular

    for arac_id in idler:                         # sadece ŞU AN görünenler
        noktalar = izler[arac_id][-30:]           # son 30 nokta (~1 saniye)

        if len(noktalar) > 1:
            cizgi = np.array(noktalar, dtype=np.int32)
            cv2.polylines(frame, [cizgi], False, (0, 255, 255), 2)

        if arac_id in hizlar:
            x_son, y_son = noktalar[-1]
            cv2.putText(frame, f"{hizlar[arac_id]:.0f} km/h",
                        (x_son + 10, y_son - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.putText(frame, f"Kare: {kare_no}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

    # --- Göster ---
    cv2.imshow("Trafik", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ========== 3. SONUÇLARI KAYDET ==========
with open("hizlar.csv", "w") as f:
    f.write("arac_id,ortalama_hiz_kmh,olcum_sayisi\n")
    for arac_id, hiz_listesi in hiz_gecmisi.items():
        ortalama = np.mean(hiz_listesi)
        olcum_sayisi = len(hiz_listesi)

        if olcum_sayisi < MIN_OLCUM:      # az ölçüm → güvenilmez
            continue                      # bu arabayı atla

        f.write(f"{arac_id},{ortalama:.1f},{olcum_sayisi}\n")

print("Sonuçlar hizlar.csv dosyasına kaydedildi.")

# ========== 4. KAPANIŞ ==========
cap.release()
cv2.destroyAllWindows()