"""
modules/area_occupancy_analyzer.py
────────────────────────────────────────────────────────────────────────────
Area-Coverage Based Parking Occupancy Analyzer
────────────────────────────────────────────────────────────────────────────

WHY THIS EXISTS
───────────────
When vehicles are densely or diagonally parked, YOLOv8's bounding-box count
becomes unreliable — vehicles overlap heavily, detections merge, and the
reported count can be 40-60% lower than reality.

THE CORE INSIGHT
────────────────
Instead of counting how many vehicles are detected, we measure HOW MUCH OF
THE PARKING AREA IS COVERED by vehicle pixels.

Even if YOLO fires 3 overlapping boxes on a single bike, or misses one bike
entirely but catches the one next to it, the UNION of all bounding boxes
across the entire parking ROI still gives an accurate estimate of total
vehicle footprint — because nearby vehicles fill in each other's gaps.

ALGORITHM
─────────
1.  User draws a ROI polygon around the parking area boundary.
2.  A binary mask is created from this polygon  (roi_mask).
3.  Every detected vehicle bounding box is painted onto a second mask
    (coverage_mask).
4.  The two masks are AND-ed → covered_roi_mask.
5.  Coverage % = covered_roi_pixels / roi_pixels × 100

This percentage is directly interpretable as occupancy:
    0%  → empty lot
    100% → every square metre is vehicle
"""

from __future__ import annotations

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from typing import Optional

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.settings import CONGESTION_BUFFER, OCCUPANCY_THRESHOLDS
from config.settings import FOOTPRINT_SCALE_BY_CLASS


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


def _get_recommendation(status: str, lot_name: str, pct: float) -> str:
    if status == "LOW":
        return (f"✅ {lot_name} has ample space ({pct}% occupancy) — "
                f"direct incoming vehicles here.")
    elif status == "MODERATE":
        return (f"🟡 {lot_name} is filling up ({pct}% occupancy) — "
                f"monitor closely and prepare alternate lot signage.")
    elif status == "HIGH":
        return (f"🟠 {lot_name} is nearly full ({pct}% occupancy) — "
                f"start redirecting vehicles to alternative lots now.")
    else:
        return (f"🔴 {lot_name} is FULL ({pct}% occupancy) — "
                f"CLOSE entry gate and redirect ALL incoming traffic.")


def _get_footprint_box(
    box: list[int],
    class_name: str,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int]:
    """
    Convert a detector box into a tighter ground-footprint box.
    The footprint is centered horizontally and anchored at the bottom edge.
    """
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame_w, x2), min(frame_h, y2)

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    wr, hr = FOOTPRINT_SCALE_BY_CLASS.get(
        class_name,
        FOOTPRINT_SCALE_BY_CLASS["default"],
    )

    fp_w = max(1, int(round(bw * wr)))
    fp_h = max(1, int(round(bh * hr)))

    cx = x1 + bw // 2
    fx1 = cx - fp_w // 2
    fx2 = fx1 + fp_w
    fy2 = y2
    fy1 = fy2 - fp_h

    fx1 = max(0, fx1)
    fy1 = max(0, fy1)
    fx2 = min(frame_w, fx2)
    fy2 = min(frame_h, fy2)

    return fx1, fy1, fx2, fy2


# ── Core analysis ─────────────────────────────────────────────────────────

def compute_area_coverage(
    detection_result:        dict,
    roi_polygon:             list[list[int]] | None,
    lot_name:                str = "Parking Lot",
    reference_spot_area_px2: float | None = None,
    full_lot_coverage_pct:   float | None = None,
) -> dict:
    """
    Compute area-based occupancy.

    Parameters
    ----------
    detection_result        : output from vehicle_detector.detect()
    roi_polygon             : list of [x, y] pixel points defining the
                              parking boundary; None = use entire frame
    lot_name                : display name shown on annotated image
    reference_spot_area_px2 : optional — average area of one parking spot
                              in pixels². If provided, an estimated spot
                              count is calculated from roi_area / spot_area.
                              This gives a sanity-check count independent
                              of YOLO detections.

    Returns
    -------
    dict with:
        coverage_pct        – calibrated occupancy %
        raw_coverage_pct    – raw % of ROI area covered by detections
        covered_area_px     – pixel count of covered area inside ROI
        roi_area_px         – pixel count of total ROI area
        vehicle_detections  – raw YOLO detection count (for reference)
        estimated_capacity  – estimated total spots from reference_spot_area_px2
        free_area_pct       – 100 - calibrated occupancy
        safe_free_pct       – free area after applying CONGESTION_BUFFER
        status / color / recommendation / annotated_image
    """
    vehicles = detection_result["vehicles"]
    W, H     = detection_result["image_size"]

    # ── Build masks ────────────────────────────────────────────────────
    roi_mask      = np.zeros((H, W), dtype=np.uint8)
    coverage_mask = np.zeros((H, W), dtype=np.uint8)

    if roi_polygon and len(roi_polygon) >= 3:
        pts = np.array(roi_polygon, dtype=np.int32)
        cv2.fillPoly(roi_mask, [pts], 255)
    else:
        roi_mask[:] = 255   # full frame

    # Paint every vehicle footprint box onto coverage mask
    for v in vehicles:
        x1, y1, x2, y2 = _get_footprint_box(
            v["box"], v["class_name"], W, H
        )
        if x2 > x1 and y2 > y1:
            coverage_mask[y1:y2, x1:x2] = 255

    # Intersect coverage with ROI → only count vehicles inside ROI
    covered_in_roi = cv2.bitwise_and(coverage_mask, roi_mask)

    roi_area_px     = int(np.sum(roi_mask > 0))
    covered_area_px = int(np.sum(covered_in_roi > 0))
    free_area_px    = roi_area_px - covered_area_px

    raw_coverage_pct = round((covered_area_px / max(roi_area_px, 1)) * 100, 1)
    raw_free_pct     = round(100.0 - raw_coverage_pct, 1)

    # Calibrate raw coverage to effective occupancy.
    # Example: if a two-wheeler lot appears full around ~35% raw coverage,
    # then 35% raw is mapped to 100% effective occupancy.
    reference_full = full_lot_coverage_pct if full_lot_coverage_pct and full_lot_coverage_pct > 0 else 100.0
    coverage_pct = round(min(100.0, (raw_coverage_pct / reference_full) * 100.0), 1)
    free_pct     = round(max(0.0, 100.0 - coverage_pct), 1)

    # Safe free area (applying congestion buffer)
    # e.g. if coverage is 80%, safe threshold is ~85%, so safe_free_pct < 0
    safe_free_pct = round(max(0.0, free_pct - CONGESTION_BUFFER * 100), 1)

    # Optional: estimate capacity from spot area reference
    estimated_capacity: int | None = None
    if reference_spot_area_px2 and reference_spot_area_px2 > 0:
        estimated_capacity = max(1, round(roi_area_px / reference_spot_area_px2))

    status, color  = _get_status(coverage_pct)
    recommendation = _get_recommendation(status, lot_name, coverage_pct)

    # ── Annotated image ────────────────────────────────────────────────
    annotated = _draw_area_overlay(
        base_image        = detection_result["annotated_image"],
        roi_polygon       = roi_polygon,
        roi_mask          = roi_mask,
        covered_mask      = covered_in_roi,
        coverage_pct      = coverage_pct,
        raw_coverage_pct  = raw_coverage_pct,
        free_pct          = free_pct,
        safe_free_pct     = safe_free_pct,
        status            = status,
        color             = color,
        lot_name          = lot_name,
        raw_detections    = len(vehicles),
        estimated_capacity= estimated_capacity,
    )

    return {
        "lot_name":           lot_name,
        "coverage_pct":       coverage_pct,
        "raw_coverage_pct":   raw_coverage_pct,
        "raw_free_pct":       raw_free_pct,
        "free_pct":           free_pct,
        "safe_free_pct":      safe_free_pct,
        "covered_area_px":    covered_area_px,
        "roi_area_px":        roi_area_px,
        "free_area_px":       free_area_px,
        "vehicle_detections": len(vehicles),
        "estimated_capacity": estimated_capacity,
        "status":             status,
        "status_color":       color,
        "recommendation":     recommendation,
        "annotated_image":    annotated,
        "inference":          detection_result.get("inference", {}),
        # raw masks exposed for any downstream use
        "roi_mask":           roi_mask,
        "covered_mask":       covered_in_roi,
    }


# ── Annotation drawing ────────────────────────────────────────────────────

def _draw_area_overlay(
    base_image:         Image.Image,
    roi_polygon:        list[list[int]] | None,
    roi_mask:           np.ndarray,
    covered_mask:       np.ndarray,
    coverage_pct:       float,
    raw_coverage_pct:   float,
    free_pct:           float,
    safe_free_pct:      float,
    status:             str,
    color:              str,
    lot_name:           str,
    raw_detections:     int,
    estimated_capacity: int | None,
) -> Image.Image:
    img     = base_image.copy().convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw    = ImageDraw.Draw(overlay)

    hex_c = color.lstrip("#")
    rc, gc, bc = int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16)

    # ── Shade the FREE area inside ROI green (what's empty) ───────────
    free_mask = cv2.bitwise_and(
        cv2.bitwise_not(covered_mask), roi_mask
    )
    free_rgba = np.zeros((*free_mask.shape, 4), dtype=np.uint8)
    free_rgba[free_mask > 0] = [39, 174, 96, 50]   # green tint, low alpha
    free_pil = Image.fromarray(free_rgba, "RGBA")
    overlay.paste(free_pil, (0, 0), free_pil)

    # ── Shade the COVERED area inside ROI with status colour ──────────
    cov_rgba = np.zeros((*covered_mask.shape, 4), dtype=np.uint8)
    cov_rgba[covered_mask > 0] = [rc, gc, bc, 60]  # status colour tint
    cov_pil = Image.fromarray(cov_rgba, "RGBA")
    overlay.paste(cov_pil, (0, 0), cov_pil)

    # ── ROI polygon outline ───────────────────────────────────────────
    if roi_polygon and len(roi_polygon) >= 3:
        pts = [tuple(p) for p in roi_polygon]
        for i in range(len(pts)):
            draw.line(
                [pts[i], pts[(i + 1) % len(pts)]],
                fill=(rc, gc, bc, 220), width=4
            )
        # Draw corner dots
        for pt in pts:
            r = 6
            draw.ellipse(
                [pt[0]-r, pt[1]-r, pt[0]+r, pt[1]+r],
                fill=(255, 255, 100, 230)
            )

    img = Image.alpha_composite(img, overlay).convert("RGB")
    draw2 = ImageDraw.Draw(img)

    # ── Fonts ─────────────────────────────────────────────────────────
    try:
        fnt_title  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        fnt_body   = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        fnt_badge  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        fnt_title = fnt_body = fnt_badge = ImageFont.load_default()

    # ── Info panel ────────────────────────────────────────────────────
    panel_lines = [
        (lot_name,                        "white", fnt_title),
        (f"Calibrated Occupancy: {coverage_pct}%", color,  fnt_body),
        (f"Effective Free:       {free_pct}%",    "white", fnt_body),
        (f"Raw Covered Area:     {raw_coverage_pct}%", "#aaaaaa", fnt_body),
        (f"YOLO Detects:  {raw_detections} vehicles", "#aaaaaa", fnt_body),
    ]
    if estimated_capacity:
        panel_lines.append(
            (f"Est. Capacity: ~{estimated_capacity} spots", "#aaaaaa", fnt_body)
        )

    panel_h = 30 + len(panel_lines) * 22 + 35
    draw2.rectangle([(10, 10), (320, 10 + panel_h)], fill=(0, 0, 0, 180))

    y = 20
    for text, fill, font in panel_lines:
        draw2.text((20, y), text, fill=fill, font=font)
        y += 22

    # Status badge
    bw = 110
    draw2.rectangle([(20, y + 4), (20 + bw, y + 28)], fill=(rc, gc, bc))
    draw2.text((26, y + 6), status, fill="white", font=fnt_badge)

    # ── Legend (bottom-left) ──────────────────────────────────────────
    W_img, H_img = img.size
    lx, ly = 10, H_img - 60
    draw2.rectangle([(lx, ly), (lx + 220, H_img - 10)], fill=(0, 0, 0, 160))
    draw2.rectangle([(lx+8, ly+8), (lx+22, ly+22)],  fill=(rc, gc, bc))
    draw2.text((lx+28, ly+8),  "Covered area", fill="white", font=fnt_body)
    draw2.rectangle([(lx+8, ly+28), (lx+22, ly+42)], fill=(39, 174, 96))
    draw2.text((lx+28, ly+28), "Free area",    fill="white", font=fnt_body)

    return img


# ── ROI polygon drawing helper (for Streamlit preview) ───────────────────

def draw_roi_preview(
    base_image:  Image.Image,
    roi_polygon: list[list[int]],
    complete:    bool = False,
) -> Image.Image:
    """
    Draw a live in-progress ROI polygon on top of the image.
    Used in the Streamlit tab to show the polygon as the user clicks points.

    Parameters
    ----------
    base_image  : original uploaded PIL image
    roi_polygon : list of [x, y] points clicked so far
    complete    : if True, close the polygon (draw last→first edge)
    """
    img  = base_image.copy().convert("RGBA")
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d    = ImageDraw.Draw(over)

    pts = [tuple(p) for p in roi_polygon]

    if len(pts) >= 2:
        edges = pts + ([pts[0]] if complete and len(pts) >= 3 else [])
        d.line(edges, fill=(255, 200, 0, 220), width=3)

    if complete and len(pts) >= 3:
        d.polygon(pts, fill=(255, 200, 0, 35))

    # Draw each vertex
    for i, pt in enumerate(pts):
        r = 7
        d.ellipse([pt[0]-r, pt[1]-r, pt[0]+r, pt[1]+r],
                  fill=(255, 255, 0, 230), outline=(0, 0, 0, 200))
        try:
            fnt = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
        except Exception:
            fnt = ImageFont.load_default()
        d.text((pt[0]+10, pt[1]-8), str(i+1), fill=(255, 255, 0, 255), font=fnt)

    return Image.alpha_composite(img, over).convert("RGB")
