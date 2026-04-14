"""
modules/vehicle_detector.py
────────────────────────────────────────────────────────────────────────────
YOLOv8-based detector for vehicles AND people.
Returns structured detection results that the occupancy / crowd modules
can consume independently.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from ultralytics import YOLO

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.settings import (
    YOLO_MODEL, VEHICLE_CLASSES, PERSON_CLASS, CONFIDENCE_THRESHOLD,
    NMS_IOU_THRESHOLD, INFERENCE_IMAGE_SIZE,
)

# ── Singleton model loader ────────────────────────────────────────────────
_model_cache: dict[str, YOLO] = {}

def get_model(model_name: str | None = None) -> YOLO:
    model_path = model_name or YOLO_MODEL
    if model_path not in _model_cache:
        _model_cache[model_path] = YOLO(model_path)
    return _model_cache[model_path]


# ── Detection result dataclass (plain dict for simplicity) ───────────────
def _make_detection(cls_id: int, cls_name: str, conf: float, box: list) -> dict:
    return {
        "class_id":   cls_id,
        "class_name": cls_name,
        "confidence": round(conf, 3),
        # box = [x1, y1, x2, y2]  in pixel coords
        "box":        [int(v) for v in box],
        "center":     [int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)],
    }


def detect(
    image: Image.Image | np.ndarray,
    conf: float = CONFIDENCE_THRESHOLD,
    model_name: str | None = None,
    iou: float = NMS_IOU_THRESHOLD,
    imgsz: int = INFERENCE_IMAGE_SIZE,
    classes: list[int] | None = None,
) -> dict:
    """
    Run YOLOv8 on *image* and return a dict with:
        {
          "vehicles": [ {class_id, class_name, confidence, box, center}, … ],
          "people":   [ {class_id, class_name, confidence, box, center}, … ],
          "all":      [ … all above combined … ],
          "annotated_image": PIL.Image   (YOLOv8 rendered overlay)
        }
    """
    model = get_model(model_name=model_name)

    if isinstance(image, Image.Image):
        img_np = np.array(image.convert("RGB"))
    else:
        img_np = image

    results = model(
        img_np,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        classes=classes,
        verbose=False,
    )[0]

    vehicles, people = [], []

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf_v = float(box.conf[0])
        xyxy   = box.xyxy[0].tolist()

        if cls_id in VEHICLE_CLASSES:
            vehicles.append(_make_detection(cls_id, VEHICLE_CLASSES[cls_id], conf_v, xyxy))
        elif cls_id == PERSON_CLASS:
            people.append(_make_detection(cls_id, "person", conf_v, xyxy))

    # Build annotated image using ultralytics render
    annotated_np = results.plot()   # BGR numpy array
    annotated_pil = Image.fromarray(annotated_np[..., ::-1])  # BGR→RGB

    return {
        "vehicles":         vehicles,
        "people":           people,
        "all":              vehicles + people,
        "annotated_image":  annotated_pil,
        "image_size":       (img_np.shape[1], img_np.shape[0]),  # (W, H)
        "inference": {
            "model": model_name or YOLO_MODEL,
            "conf": conf,
            "iou": iou,
            "imgsz": imgsz,
            "classes": classes,
        },
    }
