# VisionBoard

Real-time object detection and analytics platform powered by **YOLOv8** and **Streamlit**.

VisionBoard lets you detect, track, and analyze objects in images, videos, and live webcam feeds — all through an interactive web dashboard with built-in analytics.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Features

- **Image Detection** — Upload any image, get instant object detection with annotated bounding boxes and a detection heatmap
- **Video Analysis** — Process video files frame-by-frame with object tracking, trail visualization, and temporal analytics
- **Live Webcam Feed** — Real-time detection from your webcam with FPS and inference metrics
- **Analytics Dashboard** — Class distribution charts, confidence histograms, per-class summary tables, and detection timelines
- **Object Tracking** — Track unique objects across video frames with visual trails
- **Object Counting** — Count objects crossing a virtual line (vehicles, people, etc.)
- **Configurable Models** — Switch between YOLOv8 nano through xlarge for speed vs. accuracy tradeoffs

## Architecture

```
visionboard/
├── app.py                  # Streamlit web application
├── src/
│   ├── detector.py         # YOLOv8 detection engine
│   ├── tracker.py          # Multi-object tracking & counting
│   ├── analyzer.py         # Detection analytics & statistics
│   └── utils.py            # Image/video I/O utilities
├── tests/
│   ├── test_detector.py    # Detection data structure tests
│   ├── test_analyzer.py    # Analytics engine tests
│   └── test_utils.py       # Utility function tests
└── assets/                 # Sample images for demo
```

### Core Components

| Module | Purpose |
|--------|---------|
| `ObjectDetector` | Wraps YOLOv8 inference — handles detection, annotation drawing, and model configuration |
| `ObjectTracker` | Tracks objects across frames, counts line crossings, and renders motion trails |
| `DetectionAnalyzer` | Aggregates frame-by-frame stats into DataFrames, histograms, and summary tables |
| `utils` | Image loading, color conversion, video iteration, aspect-ratio resizing, heatmap generation |

## Setup

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
# Clone the repo
git clone https://github.com/maxscender/cv-project-2.git
cd cv-project-2

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Web Dashboard

```bash
streamlit run app.py
```

This opens the VisionBoard dashboard in your browser. Use the sidebar to:
1. Select a mode (Image / Video / Webcam)
2. Choose a YOLOv8 model variant
3. Adjust confidence and IoU thresholds

### Python API

```python
from src.detector import ObjectDetector
from src.analyzer import DetectionAnalyzer

# Initialize detector
detector = ObjectDetector(model_path="yolov8n.pt", confidence=0.3)

# Detect objects in an image
result = detector.detect_image_file("photo.jpg")

print(f"Found {result.count} objects")
for det in result.detections:
    print(f"  {det.class_name}: {det.confidence:.0%} at {det.bbox}")

# Analyze across multiple frames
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

print(f"Total crossings: {tracker.crossing_count}")
print(f"By class: {tracker.class_crossing_counts}")
```

## Running Tests

```bash
pytest
```

## Model Variants

| Model | Size | Speed | Accuracy | Use Case |
|-------|------|-------|----------|----------|
| `yolov8n` | 6 MB | Fastest | Good | Real-time / webcam |
| `yolov8s` | 22 MB | Fast | Better | Balanced |
| `yolov8m` | 50 MB | Medium | High | Video analysis |
| `yolov8l` | 83 MB | Slow | Higher | Batch processing |
| `yolov8x` | 131 MB | Slowest | Highest | Maximum accuracy |

The model weights are downloaded automatically on first run.

## Tech Stack

- **[Ultralytics YOLOv8](https://docs.ultralytics.com/)** — State-of-the-art object detection
- **[OpenCV](https://opencv.org/)** — Image and video processing
- **[Streamlit](https://streamlit.io/)** — Interactive web dashboard
- **[Plotly](https://plotly.com/)** — Analytics visualizations
- **[Pandas](https://pandas.pydata.org/)** — Data aggregation

## License

MIT
