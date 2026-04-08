"""DetectFlow — Real-Time Object Detection & Analytics Platform.

Launch with:  streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.analyzer import DetectionAnalyzer
from src.detector import ObjectDetector
from src.tracker import ObjectTracker
from src.utils import bgr_to_rgb, get_video_info, resize_with_aspect_ratio, create_heatmap

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="DetectFlow",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.title("DetectFlow")
st.sidebar.markdown("Real-time object detection & analytics")

mode = st.sidebar.radio(
    "Mode",
    ["Image Detection", "Video Analysis", "Webcam (Live)"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.subheader("Model Settings")

model_variant = st.sidebar.selectbox(
    "YOLOv8 Model",
    ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"],
    index=0,
    help="n=nano (fastest), x=xlarge (most accurate)",
)

confidence = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
iou_threshold = st.sidebar.slider("IoU Threshold", 0.0, 1.0, 0.45, 0.05)


@st.cache_resource
def get_detector(model: str, conf: float, iou: float) -> ObjectDetector:
    return ObjectDetector(model_path=model, confidence=conf, iou_threshold=iou)


detector = get_detector(model_variant, confidence, iou_threshold)


# ── Helpers ──────────────────────────────────────────────────────────────────

def show_analytics(analyzer: DetectionAnalyzer) -> None:
    """Render analytics charts from an analyzer's collected data."""
    stats = analyzer.stats

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Detections", stats.total_detections)
    col2.metric("Unique Classes", len(stats.class_counts))
    col3.metric("Avg Confidence", f"{stats.avg_confidence:.1%}")
    col4.metric("Avg Inference", f"{stats.avg_inference_ms:.1f} ms")

    if not stats.class_counts:
        return

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Detections by Class**")
        fig = px.bar(
            x=list(stats.class_counts.keys()),
            y=list(stats.class_counts.values()),
            labels={"x": "Class", "y": "Count"},
            color=list(stats.class_counts.keys()),
        )
        fig.update_layout(showlegend=False, height=350, margin=dict(t=10, b=40))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("**Confidence Distribution**")
        hist = analyzer.get_confidence_distribution()
        if hist["counts"]:
            centers = [
                (hist["bin_edges"][i] + hist["bin_edges"][i + 1]) / 2
                for i in range(len(hist["counts"]))
            ]
            fig = px.bar(
                x=centers,
                y=hist["counts"],
                labels={"x": "Confidence", "y": "Count"},
            )
            fig.update_layout(height=350, margin=dict(t=10, b=40))
            st.plotly_chart(fig, use_container_width=True)

    summary = analyzer.get_class_summary()
    if not summary.empty:
        st.markdown("**Class Summary**")
        st.dataframe(
            summary.style.format({"avg_confidence": "{:.2%}", "avg_area": "{:,.0f}"}),
            use_container_width=True,
        )


# ── Image Detection ──────────────────────────────────────────────────────────

def page_image() -> None:
    st.header("Image Detection")

    uploaded = st.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    if uploaded is None:
        st.info("Upload an image to get started, or try a sample from the `assets/` folder.")
        return

    pil_image = Image.open(uploaded).convert("RGB")
    image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    result = detector.detect(image_bgr)
    annotated = detector.draw_detections(image_bgr, result)

    col_orig, col_det = st.columns(2)
    with col_orig:
        st.markdown("**Original**")
        st.image(pil_image, use_container_width=True)
    with col_det:
        st.markdown("**Detections**")
        st.image(bgr_to_rgb(annotated), use_container_width=True)

    st.markdown("---")
    analyzer = DetectionAnalyzer()
    analyzer.add_frame(result)
    show_analytics(analyzer)

    # Heatmap
    if result.count > 0:
        st.markdown("**Detection Heatmap**")
        centers = [d.center for d in result.detections]
        heatmap = create_heatmap(centers, image_bgr.shape[:2])
        blended = cv2.addWeighted(image_bgr, 0.6, heatmap, 0.4, 0)
        st.image(bgr_to_rgb(blended), use_container_width=True)


# ── Video Analysis ───────────────────────────────────────────────────────────

def page_video() -> None:
    st.header("Video Analysis")

    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])

    if uploaded is None:
        st.info("Upload a video file to analyze.")
        return

    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded.read())
    tfile.flush()

    vid_info = get_video_info(tfile.name)
    st.markdown(
        f"**Video:** {vid_info['width']}x{vid_info['height']} | "
        f"{vid_info['fps']:.1f} FPS | {vid_info['frame_count']} frames | "
        f"{vid_info['duration_s']:.1f}s"
    )

    frame_skip = st.slider(
        "Process every Nth frame",
        1, 10, 3,
        help="Higher = faster processing, lower = more detail",
    )
    enable_tracking = st.checkbox("Enable Object Tracking", value=True)

    if not st.button("Analyze Video", type="primary"):
        return

    analyzer = DetectionAnalyzer()
    tracker = ObjectTracker() if enable_tracking else None

    cap = cv2.VideoCapture(tfile.name)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    progress = st.progress(0, text="Processing video...")
    frame_display = st.empty()
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if idx % frame_skip == 0:
            result = detector.detect(frame, track=enable_tracking)
            analyzer.add_frame(result, frame_idx=idx)

            if tracker:
                tracker.update(result)

            annotated = detector.draw_detections(frame, result)
            if tracker:
                annotated = tracker.draw_trails(annotated)

            small = resize_with_aspect_ratio(annotated, 960, 540)
            frame_display.image(bgr_to_rgb(small), caption=f"Frame {idx}")

        idx += 1
        progress.progress(
            min(idx / total_frames, 1.0),
            text=f"Processing frame {idx}/{total_frames}",
        )

    cap.release()
    progress.empty()
    frame_display.empty()

    st.success(f"Processed {analyzer.stats.total_frames} frames.")
    st.markdown("---")
    show_analytics(analyzer)

    # Timeline chart
    frame_df = analyzer.get_frame_df()
    if not frame_df.empty:
        st.markdown("**Detections Over Time**")
        fig = px.line(
            frame_df,
            x="frame",
            y="detections",
            labels={"frame": "Frame", "detections": "Objects Detected"},
        )
        fig.update_layout(height=300, margin=dict(t=10, b=40))
        st.plotly_chart(fig, use_container_width=True)

    if tracker:
        st.markdown("**Tracking Summary**")
        st.metric("Unique Objects Tracked", len(tracker.tracks))


# ── Webcam (Live) ────────────────────────────────────────────────────────────

def page_webcam() -> None:
    st.header("Webcam — Live Detection")
    st.markdown("Real-time object detection from your webcam feed.")

    run = st.toggle("Start Webcam", value=False)

    if not run:
        st.info("Toggle the switch above to start live detection.")
        return

    frame_display = st.empty()
    metrics_display = st.empty()
    analyzer = DetectionAnalyzer()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Could not access webcam. Check permissions and try again.")
        return

    stop = st.button("Stop")

    while run and not stop:
        ret, frame = cap.read()
        if not ret:
            st.warning("Lost webcam feed.")
            break

        result = detector.detect(frame)
        analyzer.add_frame(result)
        annotated = detector.draw_detections(frame, result)

        frame_display.image(bgr_to_rgb(annotated), channels="RGB", use_container_width=True)

        stats = analyzer.stats
        metrics_display.markdown(
            f"**FPS:** {stats.fps:.1f} | "
            f"**Objects:** {result.count} | "
            f"**Inference:** {result.inference_time_ms:.1f}ms"
        )

    cap.release()


# ── Routing ──────────────────────────────────────────────────────────────────

if mode == "Image Detection":
    page_image()
elif mode == "Video Analysis":
    page_video()
else:
    page_webcam()

st.sidebar.markdown("---")
st.sidebar.caption("DetectFlow — Built with YOLOv8 + Streamlit + OpenCV")
