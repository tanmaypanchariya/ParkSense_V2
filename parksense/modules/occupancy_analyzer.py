"""
modules/occupancy_analyzer.py
────────────────────────────────────────────────────────────────────────────
Takes vehicle detections + an optional ROI polygon and computes:
  – vehicle count inside ROI
  – occupancy percentage
  – safe available spaces (after congestion buffer)
  – status label + colour
  – redirect recommendation
"""

from __future__ import annotations

import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.settings import OCCUPANCY_THRESHOLDS, CONGESTION_BUFFER
from config.settings import ROI_MIN_BOX_INSIDE_RATIO


# ── Geometry helpers ──────────────────────────────────────────────────────

def point_in_polygon(point: list[int], polygon: list[list[int]]) -> bool:
    """Ray-casting algorithm to check if a point is inside a polygon."""
    if not polygon or len(polygon) < 3:
        return True   # no ROI defined → treat whole frame
    x, y = point
    n = len(polygon)
    inside = False
    px, py = polygon[0]
    for i in range(1, n + 1):
        qx, qy = polygon[i % n]
        if ((py > y) != (qy > y)) and (x < (qx - px) * (y - py) / (qy - py) + px):
            inside = not inside
        px, py = qx, qy
    return inside


def polygon_area(polygon: list[list[int]]) -> float:
    """Shoelace formula for polygon area in pixels²."""
    if not polygon or len(polygon) < 3:
        return 0.0
    n = len(polygon)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += polygon[i][0] * polygon[j][1]
        area -= polygon[j][0] * polygon[i][1]
    return abs(area) / 2.0


def _build_roi_mask(width: int, height: int, polygon: list[list[int]] | None) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    if polygon and len(polygon) >= 3:
        pts = np.array(polygon, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
    else:
        mask[:] = 255
    return mask


def _box_inside_ratio(box: list[int], roi_mask: np.ndarray) -> float:
    h, w = roi_mask.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0

    box_area = (x2 - x1) * (y2 - y1)
    if box_area <= 0:
        return 0.0

    inside_area = int(np.count_nonzero(roi_mask[y1:y2, x1:x2]))
    return inside_area / box_area


# ── Core analysis ─────────────────────────────────────────────────────────

def analyze_occupancy(
    detection_result: dict,
    total_capacity:   int,
    roi_polygon:      list[list[int]] | None = None,
    lot_name:         str = "Parking Lot",
) -> dict:
    """
    Parameters
    ----------
    detection_result : output from vehicle_detector.detect()
    total_capacity   : total marked spaces in this lot (user-defined)
    roi_polygon      : list of [x,y] pixel points; None = whole frame
    lot_name         : display name

    Returns
    -------
    dict with full analysis + annotated image
    """
    vehicles = detection_result["vehicles"]
    W, H     = detection_result["image_size"]

    # ── Filter to ROI ──────────────────────────────────────────────────
    if roi_polygon:
        roi_mask = _build_roi_mask(W, H, roi_polygon)
        vehicles_in_roi = [
            v for v in vehicles
            if (
                _box_inside_ratio(v["box"], roi_mask) >= ROI_MIN_BOX_INSIDE_RATIO
                or point_in_polygon(v["center"], roi_polygon)
            )
        ]
    else:
        vehicles_in_roi = vehicles

    count = len(vehicles_in_roi)

    # ── Occupancy math ─────────────────────────────────────────────────
    occupancy_pct   = min(100.0, round((count / max(total_capacity, 1)) * 100, 1))
    safe_capacity   = math.floor(total_capacity * (1 - CONGESTION_BUFFER))
    safe_available  = max(0, safe_capacity - count)

    # ── Status label ───────────────────────────────────────────────────
    status, color = _get_status(occupancy_pct)

    # ── Vehicle type breakdown ─────────────────────────────────────────
    breakdown: dict[str, int] = {}
    for v in vehicles_in_roi:
        breakdown[v["class_name"]] = breakdown.get(v["class_name"], 0) + 1

    # ── Recommendation ─────────────────────────────────────────────────
    recommendation = _get_recommendation(status, safe_available, lot_name)

    # ── Annotated image ────────────────────────────────────────────────
    annotated = _draw_overlay(
        detection_result["annotated_image"],
        roi_polygon, status, color,
        count, total_capacity, occupancy_pct, safe_available, lot_name
    )

    return {
        "lot_name":        lot_name,
        "vehicle_count":   count,
        "total_capacity":  total_capacity,
        "safe_capacity":   safe_capacity,
        "safe_available":  safe_available,
        "occupancy_pct":   occupancy_pct,
        "status":          status,
        "status_color":    color,
        "breakdown":       breakdown,
        "recommendation":  recommendation,
        "annotated_image": annotated,
    }


# ── Status helpers ────────────────────────────────────────────────────────

STATUS_COLORS = {
    "LOW":      "#27ae60",
    "MODERATE": "#f39c12",
    "HIGH":     "#e67e22",
    "FULL":     "#e74c3c",
}

def _get_status(pct: float) -> tuple[str, str]:
    for label, (lo, hi) in OCCUPANCY_THRESHOLDS.items():
        if lo <= pct < hi:
            return label, STATUS_COLORS[label]
    return "FULL", STATUS_COLORS["FULL"]


def _get_recommendation(status: str, available: int, name: str) -> str:
    if status == "LOW":
        return f"✅ {name} has ample space — direct incoming vehicles here."
    elif status == "MODERATE":
        return f"🟡 {name} is filling up — monitor closely, ~{available} safe spots left."
    elif status == "HIGH":
        return f"🟠 {name} is nearly full — start redirecting vehicles to alternative lots."
    else:
        return f"🔴 {name} is FULL — CLOSE entry gate and redirect ALL incoming traffic."


# ── Annotation drawing ────────────────────────────────────────────────────

def _draw_overlay(
    base_image:   Image.Image,
    roi_polygon,
    status, color,
    count, capacity, pct, available, lot_name
) -> Image.Image:
    img = base_image.copy().convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Draw ROI polygon if given
    if roi_polygon and len(roi_polygon) >= 3:
        pts = [tuple(p) for p in roi_polygon]
        # Fill with semi-transparent tint based on status
        hex_c = color.lstrip("#")
        r, g, b = int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16)
        draw.polygon(pts, fill=(r, g, b, 40), outline=(r, g, b, 200))
        # Thick outline
        for i in range(len(pts)):
            draw.line([pts[i], pts[(i+1) % len(pts)]], fill=(r, g, b, 230), width=3)

    # Info panel (top-left)
    panel_w, panel_h = 300, 130
    draw.rectangle([(10, 10), (10+panel_w, 10+panel_h)], fill=(0, 0, 0, 170))

    img = Image.alpha_composite(img, overlay)
    img = img.convert("RGB")
    draw2 = ImageDraw.Draw(img)

    # Text
    x, y = 20, 20
    try:
        font_big  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        font_med  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        font_small= ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except Exception:
        font_big = font_med = font_small = ImageFont.load_default()

    draw2.text((x, y),    lot_name,                        fill="white",  font=font_big)
    draw2.text((x, y+25), f"Vehicles: {count} / {capacity}",fill="white", font=font_med)
    draw2.text((x, y+45), f"Occupancy: {pct}%",             fill=color,   font=font_med)
    draw2.text((x, y+65), f"Safe Available: {available}",   fill="white", font=font_med)

    # Status badge
    hex_c = color.lstrip("#")
    r2, g2, b2 = int(hex_c[0:2],16), int(hex_c[2:4],16), int(hex_c[4:6],16)
    bw = 90
    draw2.rectangle([(x, y+88), (x+bw, y+115)], fill=(r2, g2, b2))
    draw2.text((x+5, y+93), status, fill="white", font=font_big)

    return img
