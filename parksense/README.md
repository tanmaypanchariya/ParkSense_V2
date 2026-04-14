# 🅿️ ParkSense AI
### Smart Parking Occupancy & Crowd Safety Intelligence System
*Final CV Lab Project — Computer Vision*

---

## 📌 Problem Statement

College campuses and large public venues have **multiple dispersed parking lots** with no central visibility system. This causes:
- Vehicles circling the campus wasting time and fuel
- Uneven load distribution across lots
- Security personnel unable to proactively redirect traffic
- Risk of congestion and internal gridlock

For large public gatherings (railway stations, festivals, rallies), there is an additional risk of **crowd surges leading to stampede** — as evidenced by the Bangalore New Year stampede (2023) and Mahakumbh crowd surge (2024).

---

## 💡 Solution

**ParkSense AI** is a computer-vision pipeline that:

1. **Detects vehicles** in any parking lot image (phone camera OR CCTV frame)
2. **Computes occupancy percentage** and **safe available spaces** (with congestion buffer)
3. **Recommends traffic redirection** to security personnel in real time
4. **Estimates crowd density** in public areas and raises alerts using the internationally recognised **Fruin Level-of-Service model**

---

## ✅ Accuracy Upgrades Implemented

The latest version includes practical improvements for dense and boundary-heavy parking scenes:

1. **Geometry-aware ROI filtering (Count mode)**
    - Vehicles are counted if enough of their box overlaps the ROI (not only center-point checks).
    - Reduces false counts when vehicles sit near polygon boundaries.

2. **Footprint-based occupancy (Area mode)**
    - Occupancy now uses a class-aware vehicle footprint near the bottom of each detection box.
    - More realistic than full-box union, especially in perspective-heavy CCTV images.

3. **Inference tuning controls in UI**
    - Select model: Fast (YOLOv8n) or Balanced (YOLOv8s)
    - Tune confidence threshold, NMS IoU, and inference resolution
    - Helps optimize for either speed demos or high-accuracy final runs.

4. **Run traceability for submissions**
    - Every output panel now shows model/confidence/IoU/resolution used.
    - Makes your results reproducible and easier to defend in viva/report.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Object Detection | **YOLOv8n** (Ultralytics) — pre-trained on COCO |
| Backend | **Python 3.10+** |
| Frontend Dashboard | **Streamlit** |
| Image Processing | **OpenCV**, **Pillow** |
| Visualisation | **Plotly** |
| Crowd Safety Model | **Fruin Level-of-Service** (ISO 20414) |

---

## 🧠 CV Techniques Used

1. **Deep Learning Object Detection** — YOLOv8 (single-shot detector with anchor-free head)
2. **Region of Interest (ROI) Filtering** — Ray-casting point-in-polygon algorithm
3. **Density Estimation** — Area-normalised person count
4. **Image Annotation & Overlay** — PIL compositing with alpha channels
5. **Perspective-based scaling** — Pixel-to-metre calibration for crowd analysis

---

## 📁 Project Structure

```
parksense/
├── app.py                      # Main Streamlit dashboard (3 tabs)
├── requirements.txt
├── config/
│   └── settings.py             # All thresholds, model config, class IDs
├── modules/
│   ├── vehicle_detector.py     # YOLOv8 inference wrapper (vehicles + people)
│   ├── occupancy_analyzer.py   # Parking occupancy logic + annotation
│   └── crowd_analyzer.py       # Crowd density + Fruin risk classification
└── README.md
```

---

## 🚀 Setup & Run

```bash
# 1. Clone / unzip project
cd parksense

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
# YOLOv8 model (yolov8n.pt) auto-downloads on first run (~6 MB)

# 4. Launch dashboard
streamlit run app.py
```

---

## 🧪 Submission-Ready Evaluation Workflow

1. Prepare a mini benchmark set:
    - 15–30 parking images across lighting conditions (day/night/shadow/rain if possible)
    - Include sparse, medium, and near-full lots.

2. For each image, annotate:
    - True occupied spots (or independent occupancy estimate)
    - Parking boundary polygon.

3. Run controlled experiments:
    - Fast profile: YOLOv8n, imgsz 640 or 768
    - Accuracy profile: YOLOv8s, imgsz 960 or 1280
    - Keep confidence and IoU fixed per profile.

4. Report metrics:
    - MAE (mean absolute error) in occupied count
    - Occupancy percentage error
    - Inference time per image
    - Failure cases (occlusion, blur, extreme perspective)

5. Add one ablation table in report:
    - Center-only ROI vs overlap-based ROI
    - Full-box area vs footprint-based area
    - YOLOv8n vs YOLOv8s

---

## 📊 How It Works

### Parking Module

```
Image Input
    ↓
YOLOv8 Detection (COCO classes: car, motorcycle, bus, truck)
    ↓
ROI Filtering (optional polygon) using ray-casting algorithm
    ↓
Occupancy % = (vehicles_detected / total_capacity) × 100
Safe Available = floor(capacity × 0.85) − vehicles_detected
    ↓
Status: LOW / MODERATE / HIGH / FULL
    ↓
Recommendation → Security personnel action
```

### Crowd Module

```
Image Input
    ↓
YOLOv8 Detection (COCO class 0: person)
    ↓
Area estimation from frame size + pixel/metre calibration
    ↓
Density = people_count / area_m²
    ↓
Fruin Level-of-Service classification:
  < 0.5 p/m²  → SAFE
  0.5–2 p/m²  → MONITOR
  2–4 p/m²    → INTERVENE
  > 4 p/m²    → CRITICAL (Stampede Risk)
    ↓
Alert + Recommended Action for security
```

---

## 📚 References

1. **Fruin, J.J.** (1971). *Pedestrian Planning and Design*. Metropolitan Association of Urban Designers and Environmental Planners.
2. **Jocher, G. et al.** (2023). *Ultralytics YOLOv8*. https://github.com/ultralytics/ultralytics
3. **Lin, T.Y. et al.** (2014). *Microsoft COCO: Common Objects in Context*. ECCV 2014.
4. **ISO 20414:2020** — Fire safety engineering — Qualitative analysis of the fire safety engineering design.

---

## 🌏 Real-World Applicability

| Domain | Application |
|---|---|
| College Campuses | Parking management, reduce vehicle congestion |
| Shopping Malls | Dynamic parking floor guidance |
| Railway Stations | Platform crowd monitoring, surge alerts |
| Festivals & Rallies | Real-time density alerts to prevent stampede |
| Smart Cities | Centralised parking + crowd intelligence hub |

---

## 👨‍💻 Author
*Final CV Lab Project Submission*
