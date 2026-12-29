# Vehicle Speed Detection

![Demo](demo.png)

Estimates vehicle speeds from traffic video using YOLOv8 object tracking and basic kinematics.

## How it works
1. **Detection + tracking:** YOLOv8 detects vehicles (car, motorcycle, bus, truck) and ByteTrack assigns each one a persistent ID across frames.
2. **Position history:** The center of each bounding box is stored per vehicle ID.
3. **Speed:** v = Δd / Δt, where Δd is the pixel distance over N frames and Δt = (N − 1) / fps. Pixels are converted to metres with an estimated scale factor, then to km/h.
4. **Smoothing:** Measuring over N = 10 frames instead of 1 reduces the relative error from box jitter.
5. **Jump filter:** A jump of more than 50 px in a single frame is physically impossible for a car, so it is treated as an ID switch and the track is reset.
6. **Output:** Average speed per vehicle is saved to `hizlar.csv`; vehicles with fewer than 10 readings are discarded as unreliable.

## Usage
```bash
pip install -r requirements.txt
python video_oku.py
```
Place a traffic video named `traffic.mp4` in the same folder. Press `q` to quit.
The demo used the free "Busy Avenue in Las Vegas" clip from [Mixkit](https://mixkit.co).

## Limitations
- The pixel-to-metre scale is a single constant, so perspective is ignored (distant cars appear slower).
- The demo video may be sped up, which inflates absolute speeds.
- Planned: perspective correction with a homography, calibrated with known road markings.
## Files
- `video_oku.py`: Turkish variable names
- `speed_detection.py`: same code with English variable names
