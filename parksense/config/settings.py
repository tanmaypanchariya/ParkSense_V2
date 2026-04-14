# ─────────────────────────────────────────────
# ParkSense AI  –  Configuration
# ─────────────────────────────────────────────

# YOLOv8 model to use  (nano is fast; use 'yolov8s.pt' for better accuracy)
YOLO_MODEL = "yolov8n.pt"

# Optional model choices exposed in UI (speed vs accuracy)
YOLO_MODEL_OPTIONS = {
    "Fast (YOLOv8n)": "yolov8n.pt",
    "Balanced (YOLOv8s)": "yolov8s.pt",
}

# COCO class IDs we care about for VEHICLES
VEHICLE_CLASSES = {
    2:  "car",
    3:  "motorcycle",
    5:  "bus",
    7:  "truck",
}

# COCO class ID for people
PERSON_CLASS = 0

# Confidence threshold for detections
CONFIDENCE_THRESHOLD = 0.35

# NMS IoU threshold and inference size
NMS_IOU_THRESHOLD = 0.45
INFERENCE_IMAGE_SIZE = 960

# Minimum fraction of a detection box that must lie inside ROI to be counted.
# Reduces boundary false positives compared to center-only filtering.
ROI_MIN_BOX_INSIDE_RATIO = 0.25

# Vehicle footprint scaling for area-coverage mode.
# We use a tighter footprint near the bottom of each bounding box instead of
# full bbox area, which better approximates ground occupancy.
FOOTPRINT_SCALE_BY_CLASS = {
    "car":        (0.72, 0.40),
    "motorcycle": (0.55, 0.30),
    "bus":        (0.82, 0.48),
    "truck":      (0.80, 0.46),
    "default":    (0.70, 0.40),
}

# ── Parking occupancy thresholds (COUNT-BASED mode) ──────────────────────
# These drive the colour-coded status badges
OCCUPANCY_THRESHOLDS = {
    "LOW":      (0,   40),   # green  – plenty of space
    "MODERATE": (40,  70),   # yellow – filling up
    "HIGH":     (70,  90),   # orange – nearly full
    "FULL":     (90, 100),   # red    – redirect vehicles
}

# ── Parking occupancy thresholds (AREA-COVERAGE mode) ────────────────────
# Based on % of ROI area covered by vehicle bounding-box union.
# Slightly tighter than count-based because bboxes over-estimate footprint.
AREA_COVERAGE_THRESHOLDS = {
    "LOW":      (0,   35),   # green  – large free patches visible
    "MODERATE": (35,  60),   # yellow – lot noticeably filling up
    "HIGH":     (60,  80),   # orange – most area occupied
    "FULL":     (80, 100),   # red    – virtually no free area; close entry
}

# Safety buffer: keep this % of capacity free to avoid congestion
# e.g. if capacity=50, safe_capacity = 50 * (1 - 0.15) = 42 vehicles
CONGESTION_BUFFER = 0.15

# ── Average parking spot size reference (pixels²) ────────────────────────
# Used in area mode to estimate total capacity from ROI area.
# Override via the UI calibration slider.
DEFAULT_SPOT_AREA_MOTORCYCLE_PX2 = 6_000
DEFAULT_SPOT_AREA_CAR_PX2        = 18_000

# Raw area-coverage percentage typically observed when a lot is effectively full.
# This is used to calibrate dense two-wheeler scenarios where physical occupancy
# can be high even though visible free pavement remains.
DEFAULT_FULL_LOT_COVERAGE_MOTORCYCLE_PCT = 35.0
DEFAULT_FULL_LOT_COVERAGE_CAR_PCT        = 60.0

# One-click area-mode presets for faster calibration.
AREA_MODE_PRESETS = {
    "Two-wheeler dense": {
        "vehicle_type_ref": "Motorcycle / Scooter",
        "spot_size_multiplier": 0.9,
        "full_lot_coverage_ref_pct": 35.0,
        "conf_thresh": 0.2,
        "nms_iou_thresh": 0.6,
        "infer_imgsz": 1280,
        "model_label": "Balanced (YOLOv8s)",
    },
    "Car lot": {
        "vehicle_type_ref": "Car / SUV",
        "spot_size_multiplier": 1.0,
        "full_lot_coverage_ref_pct": 60.0,
        "conf_thresh": 0.3,
        "nms_iou_thresh": 0.5,
        "infer_imgsz": 960,
        "model_label": "Balanced (YOLOv8s)",
    },
    "Mixed lot": {
        "vehicle_type_ref": "Car / SUV",
        "spot_size_multiplier": 0.85,
        "full_lot_coverage_ref_pct": 48.0,
        "conf_thresh": 0.25,
        "nms_iou_thresh": 0.55,
        "infer_imgsz": 960,
        "model_label": "Balanced (YOLOv8s)",
    },
}

# Crowd-specific defaults for better reliability in large venues.
CROWD_CONFIDENCE_THRESHOLD = 0.2
CROWD_AREA_MODE_DEFAULT = "Auto Active Zone"
CROWD_ACTIVE_ZONE_PADDING_PX = 60
CROWD_ACTIVE_ZONE_MIN_FRAME_PCT = 18

# ── Crowd density thresholds (Fruin Level-of-Service model) ───────────────
# Unit: people per square metre of the ENTIRE frame
CROWD_THRESHOLDS = {
    "SAFE":     (0,    0.5),  # green  – free movement
    "MONITOR":  (0.5,  2.0),  # yellow – restricted movement
    "INTERVENE":(2.0,  4.0),  # orange – impaired movement, act now
    "CRITICAL": (4.0, 9999),  # red    – stampede risk, evacuate
}

# ── Dashboard ─────────────────────────────────────────────────────────────
APP_TITLE    = "ParkSense AI"
APP_SUBTITLE = "Smart Parking Occupancy & Crowd Safety Intelligence"
APP_ICON     = "🅿️"
