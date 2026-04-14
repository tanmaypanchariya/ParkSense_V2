"""
app.py  –  ParkSense AI  |  Smart Parking & Crowd Safety Intelligence
══════════════════════════════════════════════════════════════════════════
Run with:
    streamlit run app.py

Tabs
────
1. 🅿️  Parking Analyzer    – upload image, set capacity, get occupancy report
2. 👥  Crowd Monitor        – upload image, get crowd density + risk level
3. 📊  Dashboard            – multi-lot summary table + charts
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import io, json, os, time
from config.settings import (
    YOLO_MODEL_OPTIONS,
    CONFIDENCE_THRESHOLD,
    NMS_IOU_THRESHOLD,
    INFERENCE_IMAGE_SIZE,
    PERSON_CLASS,
    CROWD_CONFIDENCE_THRESHOLD,
    CROWD_AREA_MODE_DEFAULT,
    CROWD_ACTIVE_ZONE_PADDING_PX,
    CROWD_ACTIVE_ZONE_MIN_FRAME_PCT,
)

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ParkSense AI",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"]      { font-size: 15px; font-weight: 600; }
    .metric-card {
        background: #1e1e2e; border-radius: 12px;
        padding: 16px 20px; margin: 6px 0;
        border-left: 5px solid var(--card-color, #7289da);
    }
    .metric-card h3 { margin: 0; font-size: 22px; }
    .metric-card p  { margin: 4px 0 0 0; color: #aaa; font-size: 13px; }
    .status-badge {
        display: inline-block; padding: 4px 14px;
        border-radius: 20px; font-weight: 700;
        font-size: 13px; color: white;
    }
    .recommendation-box {
        background: #1a1a2e; border-radius: 10px;
        padding: 14px 18px; font-size: 15px;
        border: 1px solid #333;
    }
</style>
""", unsafe_allow_html=True)

# ── Lazy import to avoid Streamlit re-running model load ──────────────────
@st.cache_resource(show_spinner="Loading YOLOv8 model…")
def load_detector():
    from modules.vehicle_detector import get_model
    return get_model()

# ── Session state init ────────────────────────────────────────────────────
if "lot_results" not in st.session_state:
    st.session_state.lot_results = []   # list of occupancy dicts
if "model_label" not in st.session_state:
    st.session_state.model_label = list(YOLO_MODEL_OPTIONS.keys())[0]
if "conf_thresh" not in st.session_state:
    st.session_state.conf_thresh = CONFIDENCE_THRESHOLD
if "nms_iou_thresh" not in st.session_state:
    st.session_state.nms_iou_thresh = NMS_IOU_THRESHOLD
if "infer_imgsz" not in st.session_state:
    st.session_state.infer_imgsz = INFERENCE_IMAGE_SIZE
if "crowd_conf_thresh" not in st.session_state:
    st.session_state.crowd_conf_thresh = CROWD_CONFIDENCE_THRESHOLD
if "crowd_area_mode" not in st.session_state:
    st.session_state.crowd_area_mode = CROWD_AREA_MODE_DEFAULT
if "crowd_active_zone_padding_px" not in st.session_state:
    st.session_state.crowd_active_zone_padding_px = CROWD_ACTIVE_ZONE_PADDING_PX
if "crowd_active_zone_min_frame_pct" not in st.session_state:
    st.session_state.crowd_active_zone_min_frame_pct = CROWD_ACTIVE_ZONE_MIN_FRAME_PCT


# ══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/parking.png", width=72)
    st.title("ParkSense AI")
    st.caption("Smart Parking & Crowd Safety Intelligence")
    st.divider()

    st.subheader("⚙️ Detection Settings")
    model_label = st.selectbox(
        "YOLO Model",
        options=list(YOLO_MODEL_OPTIONS.keys()),
        key="model_label",
        help="Use Balanced for final submission runs when accuracy matters more than speed.",
    )
    selected_model = YOLO_MODEL_OPTIONS[model_label]

    conf_thresh = st.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=0.9,
        step=0.05,
        key="conf_thresh",
        help="Lower → detects more (but may include false positives)",
    )
    nms_iou_thresh = st.slider(
        "NMS IoU Threshold",
        min_value=0.2,
        max_value=0.8,
        step=0.05,
        key="nms_iou_thresh",
        help="Higher keeps more overlapping boxes; lower suppresses duplicates more aggressively.",
    )
    infer_imgsz = st.select_slider(
        "Inference Resolution",
        options=[640, 768, 960, 1280],
        key="infer_imgsz",
        help="Higher resolution usually improves small-object detection but is slower.",
    )
    show_raw_detections = st.toggle("Show raw YOLO detections", value=False)
    st.divider()

    st.subheader("📷 Camera Scale (Crowd Module)")
    px_per_m = st.slider("Pixels per metre", 20, 200, 50, 5,
                         help="Calibration for crowd density. Higher = camera closer to ground.")
    st.caption("Crowd Reliability Settings")
    crowd_conf_thresh = st.slider(
        "Crowd Person Confidence",
        min_value=0.05,
        max_value=0.60,
        step=0.01,
        key="crowd_conf_thresh",
        help="Lower detects more people in dense/far scenes.",
    )
    crowd_area_mode = st.selectbox(
        "Crowd Density Area",
        options=["Auto Active Zone", "Full Frame"],
        key="crowd_area_mode",
        help="Auto Active Zone avoids false SAFE by estimating the actually occupied crowd zone.",
    )
    crowd_active_zone_padding_px = st.slider(
        "Active Zone Padding (px)",
        min_value=20,
        max_value=160,
        step=10,
        key="crowd_active_zone_padding_px",
        help="Expands crowd influence around detections before area estimation.",
    )
    crowd_active_zone_min_frame_pct = st.slider(
        "Active Zone Min Frame (%)",
        min_value=5,
        max_value=60,
        step=1,
        key="crowd_active_zone_min_frame_pct",
        help="Prevents unrealistically tiny area estimates when detections are sparse.",
    )
    st.divider()

    st.caption("Built with YOLOv8 + Streamlit")
    st.caption("Fruin Level-of-Service crowd model")


# ══════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════
tab_park, tab_crowd, tab_dash = st.tabs([
    "🅿️  Parking Analyzer",
    "👥  Crowd Monitor",
    "📊  Dashboard",
])


# ══════════════════════════════════════════════════════════════════════════
# TAB 1 – PARKING ANALYZER
# ══════════════════════════════════════════════════════════════════════════
with tab_park:
    st.header("🅿️ Parking Occupancy Analyzer")

    # ── Analysis mode selector ────────────────────────────────────────
    analysis_mode = st.radio(
        "**Analysis Mode**",
        options=["🔢 Count-Based (original)", "📐 Area-Coverage (recommended for dense parking)"],
        horizontal=True,
        help=(
            "Count-Based: counts individual YOLO detections. "
            "Accurate for well-spaced vehicles. \n\n"
            "Area-Coverage: measures % of parking area occupied by vehicle pixels. "
            "Accurate even when vehicles heavily overlap or occlude each other."
        ),
    )
    use_area_mode = "Area-Coverage" in analysis_mode

    if use_area_mode:
        st.info(
            "📐 **Area-Coverage Mode** — Draw a polygon around the parking boundary, "
            "then click Analyze. Occupancy is computed from how much of the marked area "
            "is covered by vehicles — immune to occlusion and overlapping detections.",
            icon="ℹ️"
        )
    else:
        st.caption("Upload a parking lot image (phone photo or CCTV frame). "
                   "ParkSense will detect all vehicles and compute occupancy.")

    st.divider()

    # ══════════════════════════════════════════════════════════════════
    # SHARED: upload + lot name
    # ══════════════════════════════════════════════════════════════════
    col_up, col_cfg = st.columns([2, 1])

    with col_cfg:
        st.subheader("Lot Configuration")
        lot_name = st.text_input("Parking Lot Name", "Lot A – Main Gate")

        if not use_area_mode:
            total_cap = st.number_input(
                "Total Marked Spaces", 1, 500, 30, 1,
                help="How many vehicles this lot can hold when full"
            )
            st.info(
                f"🛡️ **Safe capacity** = {int(total_cap * 0.85)} vehicles\n"
                f"(15% congestion buffer applied)", icon="ℹ️"
            )
        else:
            st.markdown("**Spot Size Calibration**")
            from config.settings import (
                DEFAULT_SPOT_AREA_MOTORCYCLE_PX2,
                DEFAULT_SPOT_AREA_CAR_PX2,
                DEFAULT_FULL_LOT_COVERAGE_MOTORCYCLE_PCT,
                AREA_MODE_PRESETS,
            )

            # Initialize area-mode controls once for a smooth preset workflow.
            if "vehicle_type_ref" not in st.session_state:
                st.session_state.vehicle_type_ref = "Motorcycle / Scooter"
            if "spot_size_multiplier" not in st.session_state:
                st.session_state.spot_size_multiplier = 1.0
            if "full_lot_coverage_ref_pct" not in st.session_state:
                st.session_state.full_lot_coverage_ref_pct = float(
                    DEFAULT_FULL_LOT_COVERAGE_MOTORCYCLE_PCT
                )

            preset_choice = st.selectbox(
                "One-click preset",
                options=list(AREA_MODE_PRESETS.keys()),
                index=0,
                key="area_mode_preset",
                help="Apply a preset, then fine-tune sliders if needed.",
            )

            if st.button("Apply Preset", key="apply_area_mode_preset"):
                preset_cfg = AREA_MODE_PRESETS[preset_choice]
                st.session_state.vehicle_type_ref = preset_cfg["vehicle_type_ref"]
                st.session_state.spot_size_multiplier = preset_cfg["spot_size_multiplier"]
                st.session_state.full_lot_coverage_ref_pct = preset_cfg[
                    "full_lot_coverage_ref_pct"
                ]
                if "conf_thresh" in preset_cfg:
                    st.session_state.conf_thresh = preset_cfg["conf_thresh"]
                if "nms_iou_thresh" in preset_cfg:
                    st.session_state.nms_iou_thresh = preset_cfg["nms_iou_thresh"]
                if "infer_imgsz" in preset_cfg:
                    st.session_state.infer_imgsz = preset_cfg["infer_imgsz"]
                if (
                    "model_label" in preset_cfg
                    and preset_cfg["model_label"] in YOLO_MODEL_OPTIONS
                ):
                    st.session_state.model_label = preset_cfg["model_label"]
                st.session_state.area_result = None
                st.rerun()

            vehicle_type_ref = st.selectbox(
                "Dominant vehicle type in this lot",
                ["Motorcycle / Scooter", "Car / SUV"],
                help="Used to estimate total capacity from ROI area",
                key="vehicle_type_ref",
            )
            spot_size_multiplier = st.slider(
                "Spot size scale", min_value=0.5, max_value=2.0, step=0.1,
                help=(
                    "1.0 = default estimate. Increase if your camera is closer "
                    "to ground (vehicles appear larger). Decrease if far/overhead."
                ),
                key="spot_size_multiplier",
            )
            base_spot_px2 = (
                DEFAULT_SPOT_AREA_MOTORCYCLE_PX2
                if "Motorcycle" in vehicle_type_ref
                else DEFAULT_SPOT_AREA_CAR_PX2
            )
            ref_spot_area_px2 = base_spot_px2 * spot_size_multiplier
            full_lot_coverage_ref_pct = st.slider(
                "Coverage at 100% full (%)",
                min_value=20.0,
                max_value=90.0,
                step=1.0,
                help=(
                    "Maps raw covered area to effective occupancy. "
                    "Use lower values for dense two-wheeler lots."
                ),
                key="full_lot_coverage_ref_pct",
            )

    with col_up:
        uploaded = st.file_uploader(
            "Upload Parking Image",
            type=["jpg", "jpeg", "png", "webp"],
            key="park_upload",
        )

    # ══════════════════════════════════════════════════════════════════
    # COUNT-BASED MODE (original flow — unchanged)
    # ══════════════════════════════════════════════════════════════════
    if uploaded and not use_area_mode:
        img_pil = Image.open(uploaded).convert("RGB")
        col_orig, col_det = st.columns(2)

        with col_orig:
            st.subheader("📸 Original Image")
            st.image(img_pil, use_container_width=True)

        with st.spinner("🔍 Running vehicle detection…"):
            from modules.vehicle_detector import detect
            from modules.occupancy_analyzer import analyze_occupancy

            det    = detect(
                img_pil,
                conf=conf_thresh,
                model_name=selected_model,
                iou=nms_iou_thresh,
                imgsz=infer_imgsz,
            )
            result = analyze_occupancy(
                detection_result=det,
                total_capacity=total_cap,
                roi_polygon=None,
                lot_name=lot_name,
            )

        with col_det:
            st.subheader("🔍 Detected Vehicles")
            st.image(
                det["annotated_image"] if show_raw_detections
                else result["annotated_image"],
                use_container_width=True
            )
            inf = det.get("inference", {})
            st.caption(
                f"Model: {inf.get('model', selected_model)} | "
                f"Conf: {inf.get('conf', conf_thresh):.2f} | "
                f"IoU: {inf.get('iou', nms_iou_thresh):.2f} | "
                f"ImgSz: {inf.get('imgsz', infer_imgsz)}"
            )

        st.divider()

        m1, m2, m3, m4 = st.columns(4)
        with m1: st.metric("🚗 Vehicles Detected",   result["vehicle_count"])
        with m2: st.metric("📊 Total Capacity",       result["total_capacity"])
        with m3:
            st.metric("📈 Occupancy", f"{result['occupancy_pct']}%",
                      delta=f"{result['vehicle_count'] - result['safe_capacity']} vs safe cap",
                      delta_color="inverse" if result["occupancy_pct"] > 70 else "normal")
        with m4: st.metric("✅ Safe Available Spaces", result["safe_available"])

        st.markdown(f"""
        <div class="recommendation-box">
          <span class="status-badge" style="background:{result['status_color']}">
            {result['status']}
          </span>
          &nbsp;&nbsp;{result['recommendation']}
        </div>
        """, unsafe_allow_html=True)

        st.divider()
        col_br, col_gauge = st.columns(2)

        with col_br:
            st.subheader("🚙 Vehicle Breakdown")
            if result["breakdown"]:
                df_br = pd.DataFrame(
                    [(k.title(), v) for k, v in result["breakdown"].items()],
                    columns=["Type", "Count"]
                )
                fig_br = px.bar(df_br, x="Type", y="Count", color="Type", text="Count",
                                color_discrete_sequence=px.colors.qualitative.Pastel)
                fig_br.update_layout(showlegend=False, height=250, margin=dict(t=10, b=10))
                st.plotly_chart(fig_br, use_container_width=True)
            else:
                st.info("No vehicles detected. Try lowering the confidence threshold.")

        with col_gauge:
            st.subheader("🔢 Occupancy Gauge")
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number", value=result["occupancy_pct"],
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Occupancy %"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": result["status_color"]},
                    "steps": [
                        {"range": [0,   40], "color": "#d5f5e3"},
                        {"range": [40,  70], "color": "#fdebd0"},
                        {"range": [70,  90], "color": "#fad7a0"},
                        {"range": [90, 100], "color": "#fadbd8"},
                    ],
                    "threshold": {"line": {"color": "red", "width": 4},
                                  "thickness": 0.75, "value": 85},
                },
            ))
            fig_g.update_layout(height=250, margin=dict(t=10, b=10))
            st.plotly_chart(fig_g, use_container_width=True)

        if st.button("➕ Add to Dashboard", key="add_to_dash_count"):
            st.session_state.lot_results = [
                r for r in st.session_state.lot_results
                if r["lot_name"] != result["lot_name"]
            ]
            saveable = {k: v for k, v in result.items() if k != "annotated_image"}
            st.session_state.lot_results.append(saveable)
            st.success(f"✅ '{lot_name}' added to the Dashboard tab!")

    # ══════════════════════════════════════════════════════════════════
    # AREA-COVERAGE MODE (new flow)
    # ══════════════════════════════════════════════════════════════════
    elif uploaded and use_area_mode:
        from streamlit_image_coordinates import streamlit_image_coordinates
        from modules.area_occupancy_analyzer import (
            compute_area_coverage, draw_roi_preview
        )

        img_pil = Image.open(uploaded).convert("RGB")

        # Session state for ROI polygon points
        if "roi_points" not in st.session_state:
            st.session_state.roi_points = []
        if "area_result" not in st.session_state:
            st.session_state.area_result = None
        # Reset polygon if a new image is uploaded
        if "last_uploaded_name" not in st.session_state:
            st.session_state.last_uploaded_name = None
        if st.session_state.last_uploaded_name != uploaded.name:
            st.session_state.roi_points         = []
            st.session_state.area_result        = None
            st.session_state.last_uploaded_name = uploaded.name

        # ── Step 1: Draw ROI ──────────────────────────────────────────
        st.subheader("Step 1 — Draw the Parking Boundary")
        st.markdown(
            "👆 **Click on the image** to place polygon vertices around the "
            "parking area. Need at least **3 points**. "
            "Click the corners/edges of the parking lot boundary."
        )

        roi_pts   = st.session_state.roi_points
        is_closed = len(roi_pts) >= 3

        preview_img = draw_roi_preview(img_pil, roi_pts, complete=is_closed)

        click_col, ctrl_col = st.columns([3, 1])

        with click_col:
            coords = streamlit_image_coordinates(
                preview_img,
                key="roi_click",
                use_column_width=True,
            )

        with ctrl_col:
            st.markdown(f"**Points placed:** {len(roi_pts)}")
            if len(roi_pts) >= 3:
                st.success("✅ Polygon ready!")
            else:
                st.warning(f"Need {3 - len(roi_pts)} more point(s)")

            st.divider()
            if st.button("↩️ Undo Last Point", disabled=len(roi_pts) == 0):
                st.session_state.roi_points.pop()
                st.session_state.area_result = None
                st.rerun()

            if st.button("🗑️ Clear All Points", disabled=len(roi_pts) == 0):
                st.session_state.roi_points  = []
                st.session_state.area_result = None
                st.rerun()

            st.divider()
            st.markdown(
                "**Tips:**\n"
                "- Click the 4 corners of the lot\n"
                "- Include the full drivable area\n"
                "- 4–8 points is usually enough"
            )

        # Add new click point if coordinates returned
        if coords is not None:
            # streamlit_image_coordinates returns coordinates relative to the
            # currently rendered image size. Convert them back to original
            # image pixels so ROI math and preview stay aligned.
            img_w, img_h = img_pil.size
            rendered_w = max(1, int(coords.get("width", img_w)))
            rendered_h = max(1, int(coords.get("height", img_h)))

            sx = img_w / rendered_w
            sy = img_h / rendered_h

            mapped_x = int(round(float(coords["x"]) * sx))
            mapped_y = int(round(float(coords["y"]) * sy))

            # Keep points inside image bounds.
            mapped_x = min(max(mapped_x, 0), img_w - 1)
            mapped_y = min(max(mapped_y, 0), img_h - 1)

            new_pt = [mapped_x, mapped_y]
            # Deduplicate: don't add same point twice on re-render
            if not roi_pts or roi_pts[-1] != new_pt:
                st.session_state.roi_points.append(new_pt)
                st.session_state.area_result = None
                st.rerun()

        # ── Step 2: Analyze ───────────────────────────────────────────
        st.divider()
        st.subheader("Step 2 — Analyze")

        analyze_disabled = len(st.session_state.roi_points) < 3

        if analyze_disabled:
            st.info("Place at least 3 polygon points on the image above, then click Analyze.")

        if st.button("🔍 Analyze Area Coverage", disabled=analyze_disabled,
                     type="primary", key="analyze_area"):
            with st.spinner("Running vehicle detection and computing area coverage…"):
                from modules.vehicle_detector import detect
                det = detect(
                    img_pil,
                    conf=conf_thresh,
                    model_name=selected_model,
                    iou=nms_iou_thresh,
                    imgsz=infer_imgsz,
                )
                area_result = compute_area_coverage(
                    detection_result        = det,
                    roi_polygon             = st.session_state.roi_points,
                    lot_name                = lot_name,
                    reference_spot_area_px2 = ref_spot_area_px2,
                    full_lot_coverage_pct   = full_lot_coverage_ref_pct,
                )
                area_result["inference"] = det.get("inference", {})
                st.session_state.area_result = area_result

        # ── Step 3: Show results ──────────────────────────────────────
        if st.session_state.area_result:
            ar = st.session_state.area_result
            st.divider()
            st.subheader("📊 Area Coverage Results")

            res_col, annot_col = st.columns(2)
            with annot_col:
                st.subheader("🗺️ Coverage Map")
                st.image(ar["annotated_image"], use_container_width=True)
                inf = ar.get("inference", {})
                st.caption(
                    f"Model: {inf.get('model', selected_model)} | "
                    f"Conf: {inf.get('conf', conf_thresh):.2f} | "
                    f"IoU: {inf.get('iou', nms_iou_thresh):.2f} | "
                    f"ImgSz: {inf.get('imgsz', infer_imgsz)}"
                )
                st.caption(
                    "🟥 Raw covered area (vehicle footprint union)  "
                    "🟩 Effective free area after calibration"
                )

            with res_col:
                # Metrics
                m1, m2 = st.columns(2)
                with m1:
                    st.metric("🎯 Calibrated Occupancy",  f"{ar['coverage_pct']}%")
                    st.metric("🟩 Effective Free",         f"{ar['free_pct']}%")
                with m2:
                    st.metric("📐 Raw Covered Area", f"{ar.get('raw_coverage_pct', ar['coverage_pct'])}%")
                    st.metric("🛡️ Safe Free Area", f"{ar['safe_free_pct']}%",
                               help="Free area after 15% congestion buffer")
                    st.metric("🔍 YOLO Detections", ar["vehicle_detections"],
                               help="Raw YOLO count (shown for reference; not used for occupancy)")

                if ar["estimated_capacity"]:
                    st.metric(
                        "🅿️ Estimated Capacity",
                        f"~{ar['estimated_capacity']} spots",
                        help=(
                            "Estimated from ROI area ÷ average spot size. "
                            "Tune the Spot Size scale slider for better accuracy."
                        )
                    )

                st.markdown("<br>", unsafe_allow_html=True)

                # Status + recommendation
                st.markdown(f"""
                <div class="recommendation-box">
                  <span class="status-badge" style="background:{ar['status_color']}">
                    {ar['status']}
                  </span>
                  &nbsp;&nbsp;{ar['recommendation']}
                </div>
                """, unsafe_allow_html=True)

                st.divider()

                # Calibrated occupancy gauge
                st.subheader("📐 Occupancy Gauge")
                fig_area = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=ar["coverage_pct"],
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={"text": "Calibrated Occupancy %"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar":  {"color": ar["status_color"]},
                        "steps": [
                            {"range": [0,   40], "color": "#d5f5e3"},
                            {"range": [40,  70], "color": "#fdebd0"},
                            {"range": [70,  90], "color": "#fad7a0"},
                            {"range": [90, 100], "color": "#fadbd8"},
                        ],
                        "threshold": {
                            "line": {"color": "red", "width": 4},
                            "thickness": 0.75,
                            "value": 90,
                        },
                    },
                ))
                fig_area.update_layout(height=240, margin=dict(t=10, b=10))
                st.plotly_chart(fig_area, use_container_width=True)

            # Save to dashboard
            if st.button("➕ Add to Dashboard", key="add_to_dash_area"):
                saveable = {
                    "lot_name":        ar["lot_name"],
                    # Normalise keys so Dashboard tab can render both modes
                    "vehicle_count":   ar["vehicle_detections"],
                    "total_capacity":  ar["estimated_capacity"] or 0,
                    "safe_capacity":   0,
                    "safe_available":  0,
                    "occupancy_pct":   ar["coverage_pct"],
                    "status":          ar["status"],
                    "status_color":    ar["status_color"],
                    "breakdown":       {},
                    "recommendation":  ar["recommendation"],
                    "mode":            "area",
                    "coverage_pct":    ar["coverage_pct"],
                    "free_pct":        ar["free_pct"],
                }
                st.session_state.lot_results = [
                    r for r in st.session_state.lot_results
                    if r["lot_name"] != ar["lot_name"]
                ]
                st.session_state.lot_results.append(saveable)
                st.success(f"✅ '{lot_name}' added to the Dashboard tab!")


# ══════════════════════════════════════════════════════════════════════════
# TAB 2 – CROWD MONITOR
# ══════════════════════════════════════════════════════════════════════════
with tab_crowd:
    st.header("👥 Crowd Density Monitor")
    st.caption(
        "Upload any image of a public gathering area. ParkSense uses the "
        "**Fruin Level-of-Service model** (ISO 20414) to classify crowd density "
        "and recommend actions for safety personnel."
    )

    # Fruin reference table
    with st.expander("📚 About the Fruin Level-of-Service Model"):
        st.markdown("""
| Density (people/m²) | Level | Interpretation |
|---|---|---|
| 0 – 0.5 | ✅ **SAFE** | Free movement possible |
| 0.5 – 2.0 | 👁️ **MONITOR** | Some restriction, watch closely |
| 2.0 – 4.0 | ⚠️ **INTERVENE** | Significantly impaired movement — act now |
| > 4.0 | 🚨 **CRITICAL** | Danger zone — stampede risk |

> *Reference: J.J. Fruin, "Pedestrian Planning and Design" (1971); adopted in modern crowd management standards including UK Green Guide & ISO 20414.*
        """)

    col_cup, col_ccfg = st.columns([2, 1])

    with col_ccfg:
        st.subheader("Zone Configuration")
        area_name = st.text_input("Zone / Area Name", "Main Entrance Plaza")
        st.caption(f"Camera scale: **{px_per_m} px/m** (set in sidebar)")

    with col_cup:
        crowd_upload = st.file_uploader(
            "Upload Crowd Image",
            type=["jpg", "jpeg", "png", "webp"],
            key="crowd_upload",
        )

    if crowd_upload:
        cimg_pil = Image.open(crowd_upload).convert("RGB")
        cc1, cc2 = st.columns(2)

        with cc1:
            st.subheader("📸 Original Image")
            st.image(cimg_pil, use_container_width=True)

        with st.spinner("🔍 Detecting people and computing crowd density…"):
            from modules.vehicle_detector import detect
            from modules.crowd_analyzer   import analyze_crowd

            cdet    = detect(
                cimg_pil,
                conf=crowd_conf_thresh,
                model_name=selected_model,
                iou=nms_iou_thresh,
                imgsz=infer_imgsz,
                classes=[PERSON_CLASS],
            )
            cresult = analyze_crowd(
                detection_result=cdet,
                area_name=area_name,
                pixels_per_metre=px_per_m,
                crowd_area_mode=(
                    "auto_active_zone"
                    if crowd_area_mode == "Auto Active Zone"
                    else "full_frame"
                ),
                active_zone_padding_px=crowd_active_zone_padding_px,
                active_zone_min_frame_pct=float(crowd_active_zone_min_frame_pct),
            )

        with cc2:
            st.subheader("👁️ Crowd Detection Overlay")
            st.image(cresult["annotated_image"], use_container_width=True)
            inf = cdet.get("inference", {})
            st.caption(
                f"Model: {inf.get('model', selected_model)} | "
                f"Conf: {inf.get('conf', crowd_conf_thresh):.2f} | "
                f"IoU: {inf.get('iou', nms_iou_thresh):.2f} | "
                f"ImgSz: {inf.get('imgsz', infer_imgsz)}"
            )

        st.divider()

        # ── Risk metrics ──────────────────────────────────────────────
        rm1, rm2, rm3 = st.columns(3)
        with rm1:
            st.metric("👥 People Detected", cresult["person_count"])
        with rm2:
            st.metric("📐 Area (estimated)", f"{cresult['area_m2']} m²")
            st.caption(f"Mode: {cresult.get('area_mode', 'Full Frame')}")
        with rm3:
            st.metric("🌡️ Crowd Density", f"{cresult['density_per_m2']:.2f} p/m²")

        # ── Risk alert ────────────────────────────────────────────────
        risk_col = cresult["risk_color"]
        st.markdown(f"""
        <div style="background:{risk_col}22; border:2px solid {risk_col};
                    border-radius:12px; padding:18px 22px; margin-top:12px;">
          <h2 style="color:{risk_col}; margin:0">
            {cresult['risk_icon']} {cresult['risk_level']}
          </h2>
          <p style="margin:8px 0 0 0; font-size:15px">{cresult['action']}</p>
        </div>
        """, unsafe_allow_html=True)

        # ── Density gauge ─────────────────────────────────────────────
        st.subheader("🌡️ Density Gauge")
        fig_cd = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=cresult["density_per_m2"],
            delta={"reference": 2.0, "valueformat": ".2f"},
            title={"text": "Crowd Density (people/m²)"},
            gauge={
                "axis": {"range": [0, 6]},
                "bar":  {"color": risk_col},
                "steps": [
                    {"range": [0,   0.5], "color": "#d5f5e3"},
                    {"range": [0.5, 2.0], "color": "#fdebd0"},
                    {"range": [2.0, 4.0], "color": "#fad7a0"},
                    {"range": [4.0, 6.0], "color": "#fadbd8"},
                ],
                "threshold": {
                    "line": {"color": "darkred", "width": 4},
                    "thickness": 0.75, "value": 4.0,
                },
            },
        ))
        fig_cd.update_layout(height=280, margin=dict(t=10, b=10))
        st.plotly_chart(fig_cd, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# TAB 3 – DASHBOARD
# ══════════════════════════════════════════════════════════════════════════
with tab_dash:
    st.header("📊 Multi-Lot Command Dashboard")

    if not st.session_state.lot_results:
        st.info("👆 Analyse parking lots in the **Parking Analyzer** tab and "
                "click **'Add to Dashboard'** to see them here.")
    else:
        lots = st.session_state.lot_results

        # ── Summary KPIs ──────────────────────────────────────────────
        total_v   = sum(r["vehicle_count"]  for r in lots)
        total_cap = sum(r["total_capacity"] for r in lots)
        avg_occ   = round(sum(r["occupancy_pct"] for r in lots) / len(lots), 1)
        full_lots = sum(1 for r in lots if r["status"] == "FULL")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("🏢 Lots Monitored",   len(lots))
        k2.metric("🚗 Total Vehicles",   f"{total_v} / {total_cap}")
        k3.metric("📈 Average Occupancy", f"{avg_occ}%")
        k4.metric("🔴 Full / Closed",    full_lots)

        st.divider()

        # ── Occupancy bar chart ───────────────────────────────────────
        df = pd.DataFrame(lots)
        fig_dash = px.bar(
            df, x="lot_name", y="occupancy_pct",
            color="status",
            color_discrete_map={
                "LOW": "#27ae60", "MODERATE": "#f39c12",
                "HIGH": "#e67e22", "FULL": "#e74c3c",
            },
            text="occupancy_pct",
            labels={"lot_name": "Parking Lot", "occupancy_pct": "Occupancy %"},
            title="Parking Lot Occupancy Overview",
        )
        fig_dash.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_dash.add_hline(y=85, line_dash="dash", line_color="red",
                           annotation_text="Redirect Threshold (85%)")
        fig_dash.update_layout(height=380, showlegend=True,
                               margin=dict(t=50, b=20))
        st.plotly_chart(fig_dash, use_container_width=True)

        # ── Lots table ────────────────────────────────────────────────
        st.subheader("📋 Detailed Status Table")
        display_df = df[[
            "lot_name", "vehicle_count", "total_capacity",
            "occupancy_pct", "safe_available", "status", "recommendation"
        ]].copy()
        display_df.columns = [
            "Lot", "Vehicles", "Capacity",
            "Occupancy %", "Safe Available", "Status", "Recommendation"
        ]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        # ── Donut: available vs occupied across all lots ───────────────
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            fig_donut = go.Figure(go.Pie(
                labels=["Occupied", "Safe Available", "Buffer Reserved"],
                values=[
                    total_v,
                    sum(r["safe_available"]   for r in lots),
                    sum(r["total_capacity"] - r["safe_capacity"] for r in lots),
                ],
                hole=0.5,
                marker_colors=["#e74c3c", "#27ae60", "#95a5a6"],
            ))
            fig_donut.update_layout(
                title="Overall Space Utilisation",
                height=320, margin=dict(t=40, b=10)
            )
            st.plotly_chart(fig_donut, use_container_width=True)

        with col_d2:
            st.subheader("🔀 Traffic Redirection Guide")
            for r in sorted(lots, key=lambda x: x["occupancy_pct"]):
                icon = {"LOW":"🟢","MODERATE":"🟡","HIGH":"🟠","FULL":"🔴"}.get(r["status"],"⚪")
                st.markdown(
                    f"**{icon} {r['lot_name']}** — {r['occupancy_pct']}% full  \n"
                    f"&nbsp;&nbsp;&nbsp;&nbsp;{r['recommendation']}"
                )

        # ── Clear button ──────────────────────────────────────────────
        if st.button("🗑️ Clear Dashboard", key="clear_dash"):
            st.session_state.lot_results = []
            st.rerun()
