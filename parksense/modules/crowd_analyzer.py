"""
modules/crowd_analyzer.py
────────────────────────────────────────────────────────────────────────────
Person-density-based crowd safety analyser.

Approach
────────
We use YOLOv8's pre-trained person detector (COCO class 0).
Crowd density is estimated as:  persons / (frame area in m²)

Since we don't have exact camera calibration, we use a configurable
pixel-per-metre scale. The Fruin Level-of-Service thresholds then map
density to a risk level. This is the same framework used in academic
crowd safety engineering (referenced in ISO 20414).

No custom training data needed.
"""

from __future__ import annotations

import math
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.settings import CROWD_THRESHOLDS

# ── Risk level colours ────────────────────────────────────────────────────
RISK_COLORS = {
    "SAFE":      "#27ae60",
    "MONITOR":   "#f39c12",
    "INTERVENE": "#e67e22",
    "CRITICAL":  "#e74c3c",
}

RISK_ICONS = {
    "SAFE":      "✅",
    "MONITOR":   "👁️",
    "INTERVENE": "⚠️",
    "CRITICAL":  "🚨",
}

RISK_ACTIONS = {
    "SAFE":
        "No action required. Crowd is well-distributed and moving freely.",
    "MONITOR":
        "Assign monitoring personnel. Watch for areas of increasing density.",
    "INTERVENE":
        "ALERT security. Open additional exit/entry paths. Announce crowd dispersal.",
    "CRITICAL":
        "EMERGENCY PROTOCOL: Immediately stop inflow, deploy all available "
        "personnel, announce evacuation routes, alert emergency services.",
}


def analyze_crowd(
    detection_result: dict,
    area_name:        str   = "Zone",
    pixels_per_metre: float = 50.0,   # camera calibration (adjustable in UI)
    roi_polygon:      list  = None,
    crowd_area_mode:  str   = "full_frame",
    active_zone_padding_px: int = 60,
    active_zone_min_frame_pct: float = 18.0,
) -> dict:
    """
    Parameters
    ----------
    detection_result  : output from vehicle_detector.detect()
    area_name         : display label
    pixels_per_metre  : used to convert frame pixels → real-world area
    roi_polygon       : optional polygon, same as occupancy module

    Returns
    -------
    dict with risk analysis + annotated image
    """
    from modules.occupancy_analyzer import point_in_polygon

    people   = detection_result["people"]
    W, H     = detection_result["image_size"]
    area_mode_label = "Full Frame"
    zone_polygon = None

    # ── Filter to ROI ──────────────────────────────────────────────────
    if roi_polygon and len(roi_polygon) >= 3:
        people_in_roi = [p for p in people
                         if point_in_polygon(p["center"], roi_polygon)]
        # Compute ROI area
        from modules.occupancy_analyzer import polygon_area
        area_px2 = polygon_area(roi_polygon)
        area_mode_label = "ROI Polygon"
        zone_polygon = roi_polygon
    elif crowd_area_mode == "auto_active_zone":
        people_in_roi = people
        active_mask, active_area_px2, active_zone_polygon = _build_active_zone_mask(
            people=people_in_roi,
            width=W,
            height=H,
            padding_px=active_zone_padding_px,
            min_frame_pct=active_zone_min_frame_pct,
        )
        if active_mask is not None and active_area_px2 > 0:
            area_px2 = float(active_area_px2)
            zone_polygon = active_zone_polygon
            area_mode_label = "Auto Active Zone"
        else:
            area_px2 = float(W * H)
            area_mode_label = "Full Frame"
    else:
        people_in_roi = people
        area_px2 = float(W * H)
        area_mode_label = "Full Frame"

    count = len(people_in_roi)

    # ── Density calculation ────────────────────────────────────────────
    area_m2        = area_px2 / (pixels_per_metre ** 2)
    area_m2        = max(area_m2, 1.0)   # avoid div/0
    density        = round(count / area_m2, 3)   # people / m²

    # ── Risk level ─────────────────────────────────────────────────────
    risk_level, risk_color = _get_risk(density)

    # ── Heatmap-style bounding-box density overlay ─────────────────────
    annotated = _draw_crowd_overlay(
        detection_result["annotated_image"],
        people=people_in_roi,
        zone_polygon=zone_polygon,
        count=count,
        density=density,
        risk_level=risk_level,
        risk_color=risk_color,
        area_name=area_name,
        area_mode_label=area_mode_label,
    )

    return {
        "area_name":       area_name,
        "person_count":    count,
        "density_per_m2":  density,
        "area_m2":         round(area_m2, 1),
        "risk_level":      risk_level,
        "risk_color":      risk_color,
        "risk_icon":       RISK_ICONS[risk_level],
        "action":          RISK_ACTIONS[risk_level],
        "area_mode":       area_mode_label,
        "annotated_image": annotated,
    }


# ── Helpers ───────────────────────────────────────────────────────────────

def _get_risk(density: float) -> tuple[str, str]:
    for label, (lo, hi) in CROWD_THRESHOLDS.items():
        if lo <= density < hi:
            return label, RISK_COLORS[label]
    return "CRITICAL", RISK_COLORS["CRITICAL"]


def _build_active_zone_mask(
    people: list[dict],
    width: int,
    height: int,
    padding_px: int,
    min_frame_pct: float,
) -> tuple[np.ndarray | None, int, list[list[int]] | None]:
    if not people:
        return None, 0, None

    mask = np.zeros((height, width), dtype=np.uint8)

    for p in people:
        x1, y1, x2, y2 = p["box"]
        x1 = max(0, x1 - padding_px)
        y1 = max(0, y1 - padding_px)
        x2 = min(width - 1, x2 + padding_px)
        y2 = min(height - 1, y2 + padding_px)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

    kernel_size = max(3, (padding_px // 2) * 2 + 1)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    frame_area = width * height
    min_area = int(frame_area * (max(1.0, min_frame_pct) / 100.0))
    current_area = int(np.count_nonzero(mask))

    if current_area < min_area:
        xs1 = [p["box"][0] for p in people]
        ys1 = [p["box"][1] for p in people]
        xs2 = [p["box"][2] for p in people]
        ys2 = [p["box"][3] for p in people]

        bx1 = max(0, min(xs1) - padding_px)
        by1 = max(0, min(ys1) - padding_px)
        bx2 = min(width - 1, max(xs2) + padding_px)
        by2 = min(height - 1, max(ys2) + padding_px)

        bw = max(1, bx2 - bx1)
        bh = max(1, by2 - by1)
        scale = math.sqrt(min_area / max(1, bw * bh))

        cx = (bx1 + bx2) // 2
        cy = (by1 + by2) // 2
        half_w = int((bw * scale) / 2)
        half_h = int((bh * scale) / 2)

        ex1 = max(0, cx - half_w)
        ey1 = max(0, cy - half_h)
        ex2 = min(width - 1, cx + half_w)
        ey2 = min(height - 1, cy + half_h)
        cv2.rectangle(mask, (ex1, ey1), (ex2, ey2), 255, -1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    zone_polygon = None
    if contours:
        contour = max(contours, key=cv2.contourArea)
        epsilon = 0.01 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        points = approx if len(approx) >= 3 else contour
        zone_polygon = [[int(pt[0][0]), int(pt[0][1])] for pt in points]

    return mask, int(np.count_nonzero(mask)), zone_polygon


def _draw_crowd_overlay(
    base_image,
    people,
    zone_polygon,
    count,
    density,
    risk_level,
    risk_color,
    area_name,
    area_mode_label,
) -> Image.Image:
    img   = base_image.copy().convert("RGBA")
    over  = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw  = ImageDraw.Draw(over)

    hex_c = risk_color.lstrip("#")
    r2, g2, b2 = int(hex_c[0:2],16), int(hex_c[2:4],16), int(hex_c[4:6],16)

    # Draw active crowd area / ROI
    if zone_polygon and len(zone_polygon) >= 3:
        pts = [tuple(p) for p in zone_polygon]
        draw.polygon(pts, fill=(r2, g2, b2, 30), outline=(r2, g2, b2, 200))

    # Highlight each detected person with a red/orange circle at their centre
    for p in people:
        cx, cy = p["center"]
        draw.ellipse([(cx-12, cy-12), (cx+12, cy+12)],
                     fill=(r2, g2, b2, 160), outline=(255, 255, 255, 200))

    img = Image.alpha_composite(img, over).convert("RGB")
    draw2 = ImageDraw.Draw(img)

    try:
        font_big   = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        font_med   = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font_big = font_med = ImageFont.load_default()

    # Info panel
    draw2.rectangle([(10, 10), (330, 160)], fill=(0, 0, 0, 180))
    draw2.text((20, 18),  area_name,                              fill="white", font=font_big)
    draw2.text((20, 42),  f"People detected: {count}",            fill="white", font=font_med)
    draw2.text((20, 62),  f"Density: {density:.2f} p/m²",         fill=risk_color, font=font_med)
    draw2.text((20, 82),  f"Area Mode: {area_mode_label}",        fill="#aaaaaa", font=font_med)
    draw2.text((20, 106), f"Risk: {RISK_ICONS[risk_level]} {risk_level}", fill=risk_color, font=font_big)

    return img
