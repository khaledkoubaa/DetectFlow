<div align="center">

# DetectFlow

**Real-time object detection and analytics platform**

Detect, track, and analyze objects in images, videos, and live webcam feeds through an interactive web dashboard with built-in analytics.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-FF6F00?logo=yolo&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E)

[Getting Started](#getting-started) · [Features](#features) · [Usage](#usage) · [API Reference](#python-api) · [Tests](#running-tests)

</div>

---

## Demo

> Upload an image or video, and DetectFlow returns annotated detections, class breakdowns, confidence distributions, and heatmaps — all in real time.

<!--
Add screenshots or a GIF here after running the app:
  streamlit run app.py
Then capture the dashboard and place images in assets/

![Dashboard Screenshot](assets/demo_screenshot.png)
-->

| Image Detection | Video Analysis | Analytics Dashboard |
|:---:|:---:|:---:|
| Annotated bounding boxes with class labels and confidence scores | Frame-by-frame tracking with motion trails and object counting | Class distributions, confidence histograms, and summary tables |

---

## Features

| Feature | Description |
|---------|-------------|
| **Image Detection** | Upload any image — get annotated bounding boxes, labels, and a detection heatmap |
| **Video Analysis** | Process videos frame-by-frame with object tracking, trail visualization, and temporal charts |
| **Live Webcam** | Real-time detection with live FPS and inference metrics |
| **Analytics Dashboard** | Class distribution bar charts, confidence histograms, per-class summary tables |
| **Object Tracking** | Track unique objects across video frames with color-coded motion trails |
| **Object Counting** | Count objects crossing a configurable virtual line (vehicles, pedestrians, etc.) |
| **Model Selection** | Switch between YOLOv8 nano (fastest) through xlarge (most accurate) from the sidebar |

---

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
git clone https://github.com/maxscender/detectflow.git
cd detectflow

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

> YOLOv8 model weights (~6 MB for nano) are downloaded automatically on first run.

### Launch

```bash
streamlit run app.py
```

Open the dashboard in your browser, then use the sidebar to:
1. Pick a mode — **Image**, **Video**, or **Webcam**
2. Select a YOLOv8 model variant
3. Adjust confidence and IoU thresholds

---

## Usage

### Python API

Use the detection engine directly in your own scripts:

```python
from src.detector import ObjectDetector
from src.analyzer import DetectionAnalyzer

detector = ObjectDetector(model_path="yolov8n.pt", confidence=0.3)

# Run detection on an image file
result = detector.detect_image_file("photo.jpg")

print(f"Found {result.count} objects")
for det in result.detections:
    print(f"  {det.class_name}: {det.confidence:.0%} at {det.bbox}")

# Aggregate stats
analyzer = DetectionAnalyzer()
analyzer.add_frame(result)
print(analyzer.get_class_summary())
```

### Video Processing with Tracking

```python
from src.detector import ObjectDetector
from src.tracker import ObjectTracker
from src.utils import iter_video_frames

detector = ObjectDetector()
tracker = ObjectTracker(direction="down")

for idx, frame in iter_video_frames("traffic.mp4", skip=2):
    result = detector.detect(frame, track=True)
    crossings = tracker.update(result)
    if crossings:
        print(f"Frame {idx}: {crossings} new crossing(s)")

print(f"Total: {tracker.crossing_count}")
print(f"By class: {tracker.class_crossing_counts}")
```

---

## Architecture

```
detectflow/
├── app.py                  # Streamlit web application (3 modes)
├── src/
│   ├── detector.py         # YOLOv8 detection engine
│   ├── tracker.py          # Multi-object tracking & line counting
│   ├── analyzer.py         # Detection analytics & statistics
│   └── utils.py            # Image/video I/O, heatmaps
├── tests/
│   ├── test_detector.py
│   ├── test_analyzer.py
│   └── test_utils.py
├── assets/                 # Sample images
├── requirements.txt
└── pyproject.toml
```

### How It Works

```
Input (image/video/webcam)
        │
        ▼
┌───────────────┐     ┌────────────────┐     ┌──────────────────┐
│ ObjectDetector │────▶│ ObjectTracker  │────▶│ DetectionAnalyzer│
│   (YOLOv8)    │     │ (tracking +    │     │  (stats, charts, │
│               │     │  counting)     │     │   DataFrames)    │
└───────────────┘     └────────────────┘     └──────────────────┘
        │                     │                        │
        ▼                     ▼                        ▼
  Annotated Frame    Motion Trails &          Analytics Dashboard
  + Bounding Boxes   Crossing Count           + Heatmap Overlay
```

### Core Components

| Module | Responsibility |
|--------|---------------|
| `ObjectDetector` | Wraps YOLOv8 — runs inference, draws bounding boxes, manages model config |
| `ObjectTracker` | Assigns persistent IDs across frames, counts line crossings, renders trails |
| `DetectionAnalyzer` | Collects per-frame stats into Pandas DataFrames for charting and export |
| `utils` | Image loading, BGR/RGB conversion, video frame iteration, heatmap generation |

---

## Model Variants

| Model | Size | Speed | Accuracy | Best For |
|-------|------|-------|----------|----------|
| `yolov8n` | 6 MB | Fastest | Good | Real-time / webcam |
| `yolov8s` | 22 MB | Fast | Better | Balanced workflows |
| `yolov8m` | 50 MB | Medium | High | Video analysis |
| `yolov8l` | 83 MB | Slow | Higher | Batch processing |
| `yolov8x` | 131 MB | Slowest | Highest | Maximum accuracy |

---

## Running Tests

```bash
pytest
```

Tests cover the detection data structures, analytics aggregation, and image utility functions without requiring GPU or model weights.

---

## Tech Stack

| Tool | Role |
|------|------|
| [Ultralytics YOLOv8](https://docs.ultralytics.com/) | Object detection and tracking |
| [OpenCV](https://opencv.org/) | Image and video processing |
| [Streamlit](https://streamlit.io/) | Interactive web dashboard |
| [Plotly](https://plotly.com/) | Analytics visualizations |
| [Pandas](https://pandas.pydata.org/) | Data aggregation and export |

---

## License

[MIT](LICENSE)
