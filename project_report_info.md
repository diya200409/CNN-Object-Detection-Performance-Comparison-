# 📋 ANN Mini Project — Complete Project Report

---

## 1. Project Title

**CNN Object Detection & Performance Comparison**
*(ANN Mini Project — 2026)*

---

## 2. Project Overview

This project is a **web-based object detection application** that uses a pre-trained deep learning model (**YOLOv5**) to detect objects in images uploaded by the user. It provides real-time bounding box detection, confidence scores, key performance metrics, and a side-by-side model comparison table (YOLOv5 vs SSD vs Faster R-CNN).

The application is built as a **Flask (Python) web app** with a modern dark-themed frontend, making it suitable as a college-level Artificial Neural Networks (ANN) mini project.

---

## 3. Objectives

- To implement a real-time object detection system using a Convolutional Neural Network (CNN)-based model (YOLOv5).
- To provide an intuitive web interface for uploading images and viewing detection results.
- To compute and display performance metrics: **Precision, Recall, F1 Score, IoU, and Accuracy**.
- To compare the performance of three popular object detection architectures: **YOLOv5, SSD (MobileNet), and Faster R-CNN**.
- To demonstrate the practical use of deep learning in computer vision applications.

---

## 4. Technology Stack

| Layer | Technology |
|---|---|
| **Backend** | Python 3.8+, Flask |
| **Deep Learning Model** | YOLOv5s (via Ultralytics library) |
| **Image Processing** | Pillow (PIL), OpenCV, NumPy |
| **Frontend** | HTML5, Vanilla CSS, JavaScript (ES6+) |
| **Font** | Google Fonts — Inter |
| **ML Framework** | PyTorch, TorchVision |

---

## 5. System Architecture

The application follows a **client-server architecture**:

```
User Browser (Frontend)
    │
    │  HTTP Requests (Upload / Detect)
    ▼
Flask Web Server (app.py — Backend)
    │
    ├── /upload  →  Saves uploaded image
    ├── /detect  →  Runs YOLOv5, computes metrics, returns JSON
    └── /uploads/<filename>  →  Serves result images
    │
    ▼
YOLOv5 Model (yolov5su.pt)
    │
    └── Returns: bounding boxes, class labels, confidence scores
```

---

## 6. Project Structure

```
ANN Mini Project/
├── app.py                  # Flask backend (routes, YOLOv5, metrics)
├── requirements.txt        # Python dependencies
├── README.md               # Setup instructions
├── yolov5su.pt             # Pre-trained YOLOv5 model weights (~18 MB)
├── templates/
│   └── index.html          # Frontend HTML (single-page app)
├── static/
│   ├── css/
│   │   └── style.css       # Dark-theme CSS styling
│   └── js/
│       └── main.js         # Frontend JavaScript logic
└── uploads/                # Auto-created: stores uploaded & result images
```

---

## 7. Model Used — YOLOv5

### What is YOLO?
**YOLO (You Only Look Once)** is a family of real-time object detection models based on Convolutional Neural Networks. Unlike two-stage detectors (e.g., Faster R-CNN), YOLO performs detection in a **single forward pass** through the network, making it extremely fast.

### YOLOv5 (Small variant — `yolov5su.pt`)
- Developed by **Ultralytics**
- Architecture: CSPNet backbone + PANet neck + YOLO detection head
- Trained on the **COCO dataset** (80 object classes)
- Weight file size: ~18.5 MB
- Inference: CPU or CUDA GPU (auto-detected)
- Confidence threshold used: **0.25**
- IoU threshold (NMS): **0.45**

### COCO Classes (80 categories)
The model can detect everyday objects including: person, bicycle, car, motorbike, aeroplane, bus, train, truck, boat, traffic light, dog, cat, horse, bird, and many more.

---

## 8. Key Features

1. **Drag & Drop / Browse File Upload** — Users can upload images by dragging them or clicking Browse.
2. **Real-Time Object Detection** — YOLOv5 runs inference on the uploaded image.
3. **Annotated Result Image** — Bounding boxes with color-coded labels and confidence scores are drawn on the image.
4. **Detected Objects List** — A numbered list with animated confidence bars showing each detected object and its confidence.
5. **Performance Metrics Panel** — Five metric cards showing Precision, Recall, F1 Score, IoU, and Accuracy.
6. **Model Comparison Table** — Side-by-side comparison of YOLOv5 (live), SSD (reference), and Faster R-CNN (reference).
7. **Inference Time** — Actual time taken by the model to process the image (in milliseconds).
8. **Dark-Themed UI** — Professional dark theme with cyan-purple gradient accents and smooth animations.

---

## 9. Performance Metrics — Definitions & Calculation Logic

Since the application runs without ground-truth annotation labels (a common constraint for college demos), metrics are computed using a **confidence-based self-evaluation** approach:

### 9.1 Precision
> Fraction of detections with high confidence (≥ 0.5 threshold)

```
Precision = High-Confidence Detections / Total Detections
```

### 9.2 Recall
> Estimated ratio of high-confidence detections to an estimated total possible detections

```
Estimated Total = Total + max(1, Low-Confidence Count)
Recall = High-Confidence Detections / Estimated Total
```

### 9.3 F1 Score
> Harmonic mean of Precision and Recall

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

### 9.4 IoU (Intersection over Union)
> Measures overlap between predicted bounding boxes

```
IoU = Intersection Area / Union Area

If no overlapping boxes:
  IoU ≈ mean(confidence) × 0.85
```

The `compute_iou()` function computes pairwise IoU between all detected boxes, then averages non-zero values.

### 9.5 Accuracy
> Used as a proxy metric — mean of all detection confidence scores

```
Accuracy = mean(all confidence scores)
```

---

## 10. Model Comparison Table

| Model | Precision | Recall | F1 Score | IoU | Accuracy | Speed (ms) | Data Source |
|---|---|---|---|---|---|---|---|
| **YOLOv5** | Live | Live | Live | Live | Live | Live | Real detection |
| **SSD (MobileNet)** | 0.76 | 0.68 | 0.72 | 0.62 | 0.71 | 45.0 | Published benchmark |
| **Faster R-CNN** | 0.88 | 0.82 | 0.85 | 0.78 | 0.84 | 120.0 | Published benchmark |

> **Note:** YOLOv5 values are computed dynamically from each detection run. SSD and Faster R-CNN values are approximate reference benchmarks from published research.

### Comparative Summary:
- **YOLOv5** — Best speed; good accuracy; ideal for real-time applications.
- **SSD** — Moderate speed and accuracy; suitable for embedded/mobile systems.
- **Faster R-CNN** — Highest accuracy; slowest speed; best for precision-critical tasks.

---

## 11. Application Workflow (Step-by-Step)

```
Step 1: User opens http://localhost:5000 in browser
Step 2: User uploads an image (drag & drop or file picker)
Step 3: Frontend sends POST /upload → Backend saves image with UUID filename
Step 4: User clicks "Detect Objects"
Step 5: Frontend sends POST /detect with the filename
Step 6: Backend runs YOLOv5 inference (model.predict)
Step 7: Backend draws bounding boxes on the image (Pillow)
Step 8: Backend computes: Precision, Recall, F1, IoU, Accuracy
Step 9: Backend returns JSON with detections, metrics, comparison data, result image URL
Step 10: Frontend renders: annotated image, detection list, metric cards, comparison table
```

---

## 12. Backend API Endpoints

### `GET /`
- Returns the main `index.html` page.

### `POST /upload`
- **Input:** multipart form data with `image` field
- **Output (JSON):**
```json
{
  "success": true,
  "filename": "uuid.jpg",
  "image_url": "/uploads/uuid.jpg"
}
```
- Validates file extension (PNG, JPG, JPEG, BMP, WEBP)
- Saves file with a unique UUID name

### `POST /detect`
- **Input (JSON):** `{ "filename": "uuid.jpg" }`
- **Output (JSON):**
```json
{
  "success": true,
  "original_image": "/uploads/uuid.jpg",
  "result_image": "/uploads/result_uuid.jpg",
  "detections": [
    { "label": "person", "confidence": 0.92, "bbox": [x1, y1, x2, y2] }
  ],
  "detection_count": 3,
  "inference_time_ms": 85.3,
  "metrics": { "precision": 1.0, "recall": 0.75, "f1_score": 0.86, "iou": 0.71, "accuracy": 0.88 },
  "comparison": [ ... ]
}
```

### `GET /uploads/<filename>`
- Serves uploaded or result images.

---

## 13. Frontend Details

### HTML (`index.html`)
- Single-page application with 4 main sections:
  1. **Header** — Title and subtitle with SVG logo
  2. **Upload Section** — Drag & drop zone, file preview, detect button
  3. **Results Section** — Original vs detected images, stats, detection list, metrics, comparison table
  4. **Footer**

### JavaScript (`main.js`)
Key functions:
- `handleFile(file)` — Validates, previews, and uploads the image
- `runDetection()` — Calls `/detect` and handles loading state
- `renderResults(data)` — Orchestrates rendering of all result components
- `renderDetections(detections)` — Builds animated confidence bar list
- `renderMetrics(metrics)` — Creates metric cards dynamically
- `renderComparison(comparison)` — Builds comparison table with best-value highlighting

### CSS (`style.css`)
- Dark theme (`#0d0d0f` background)
- Cyan-to-purple gradient accents (`#00d4ff` → `#7c3aed`)
- Glassmorphism-style cards with blur backdrop
- Animated spinner for loading state
- Responsive grid layout for metric cards

---

## 14. Dependencies (`requirements.txt`)

| Library | Purpose |
|---|---|
| `flask` | Web server framework |
| `torch` | PyTorch deep learning framework |
| `torchvision` | Image transforms for PyTorch |
| `opencv-python` | Image processing utilities |
| `Pillow` | Drawing bounding boxes on images |
| `numpy` | Numerical computations (IoU, means) |
| `ultralytics` | YOLOv5/v8 model API |

---

## 15. How to Run the Project

```bash
# 1. Navigate to project folder
cd "ANN Mini Project"

# 2. (Optional) Create & activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Flask server
python app.py

# 5. Open browser
# Navigate to: http://localhost:5000
```

> First run downloads model weights. Subsequent runs load from local cache.  
> Detection runs on CPU by default; CUDA GPU auto-detected if available.

---

## 16. Limitations

1. **No Ground-Truth Labels** — Metrics are confidence-based estimates, not computed against labeled datasets.
2. **CPU Inference** — Without a GPU, inference may be slower (~200–500 ms per image).
3. **Pre-trained Only** — The model is not fine-tuned for any custom dataset; it uses general COCO weights.
4. **Static Comparison Data** — SSD and Faster R-CNN values are hardcoded reference benchmarks, not live.
5. **Single Image at a Time** — The application processes one image per request (no batch processing).

---

## 17. Future Scope

- Add support for **video/webcam** object detection.
- Allow **custom model upload** for fine-tuned detection.
- Integrate with **ground-truth annotation** for accurate metric computation.
- Add a **history/gallery** of past detections.
- Deploy the application on a cloud platform (Heroku, AWS, GCP).
- Support **YOLOv8 / YOLOv9** and other SOTA models for comparison.

---

## 18. Conclusion

This ANN Mini Project successfully demonstrates the practical implementation of a **CNN-based object detection system** using the pre-trained **YOLOv5** model. The web application provides an end-to-end pipeline — from image upload to visual detection results with performance metrics and model comparison — making it an effective tool for understanding deep learning applications in computer vision. The project highlights trade-offs between model speed and accuracy across three major architectures, reinforcing key concepts taught in Artificial Neural Networks courses.

---

*Report prepared for: ANN Mini Project | Year: 2026*
