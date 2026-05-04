# CNN Object Detection & Performance Comparison

A Flask web application that performs real-time object detection using YOLOv5 and displays performance metrics with model comparison.

## Tech Stack

- **Frontend:** HTML, CSS, JavaScript (no frameworks)
- **Backend:** Python Flask
- **Model:** YOLOv5s (pretrained, via PyTorch Hub)

## Features

- Upload images via drag & drop or file picker
- Real-time object detection with bounding boxes
- Detected objects list with confidence scores
- Performance metrics: Precision, Recall, F1 Score, IoU, Accuracy
- Model comparison table: YOLOv5 vs SSD vs Faster R-CNN

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Internet connection (first run only — to download YOLOv5 weights)

## Steps to Run

### 1. Open terminal in the project folder

```bash
cd "ANN Mini Project"
```

### 2. (Optional) Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

### 5. Open in browser

Navigate to: **http://localhost:5000**

## Project Structure

```
ANN Mini Project/
├── app.py                  # Flask backend (routes, YOLOv5, metrics)
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── templates/
│   └── index.html          # Frontend HTML
├── static/
│   ├── css/
│   │   └── style.css       # Styling (dark theme)
│   └── js/
│       └── main.js         # Frontend logic
└── uploads/                # Auto-created: stores images
```

## Notes

- The first run downloads the YOLOv5 model (~14 MB). Subsequent runs load from cache.
- Detection runs on CPU by default. If you have a CUDA GPU, PyTorch will use it automatically.
- Performance metrics are simplified/estimated (no ground-truth labels required).
- SSD and Faster R-CNN values in the comparison table are reference benchmarks.
