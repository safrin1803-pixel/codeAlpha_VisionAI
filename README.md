# AI-Powered Intelligent Multi-Object Detection, Custom Model Training & Real-Time Tracking System

A complete, end-to-end Computer Vision and Full-Stack AI application built with **YOLO11**, **ByteTrack**, **OpenCV**, **PyTorch**, **Flask**, **SQLite**, **React**, **Tailwind CSS**, and **Recharts**.

---

## Key Features

- **6 Target Object Classes**: `Person`, `Car`, `Motorcycle`, `Bus`, `Truck`, `Bicycle`
- **Custom Dataset Pipeline**: Automated COCO128 filtering/remapping, SHA-256 duplicate removal, bounding box validation, 70% / 20% / 10% train/val/test splitting, `dataset.yaml` generation, preprocessing & augmentation previews (horizontal flip, rotation, brightness/contrast, 2x2 mosaic).
- **Real YOLO11 Transfer Learning & Evaluation**: Local CPU/GPU training (`training/train.py`) + Google Colab GPU notebook (`training/Google_Colab_Training.ipynb`), real validation (`training/evaluate.py`) with mAP@50, mAP@50-95, Precision, Recall, Confusion Matrix, and PR Curve, plus 1-click import of `best.pt`.
- **Real-Time Detection & ByteTrack Tracking**: Live webcam MJPEG stream and video upload processing with unique persistent tracking IDs, trajectory trails, and start/pause/stop/screenshot controls.
- **Intelligent Object Counting**: Unique ID-deduplicated counts for pedestrians, total vehicles, and each vehicle category, plus configurable virtual counting line crossing detection.
- **SQLite Persistence & CSV Reports**: Full session history, frame-level detections, tracking trajectories, training runs, and evaluation metrics stored in `backend/object_detection.db` with downloadable CSV reports.
- **10-Page Dark AI Dashboard**: Overview, Live Object Detection, Video Upload & Analysis, Object Tracking, Object Counting, Custom Model Training, Model Evaluation, Detection Analytics, Detection History, and Settings.

---

## Project Structure

```text
├── backend/
│   ├── app.py                  # Flask REST API & MJPEG streaming server
│   ├── detection.py            # YOLO11 inference & annotation renderer
│   ├── tracking.py             # ByteTrack trajectory & ID manager
│   ├── counting.py             # Object counting & virtual line crossing
│   ├── video_processing.py     # Webcam & uploaded video pipeline
│   ├── database.py             # SQLite schema & queries
│   ├── training.py             # Backend training job runner
│   ├── evaluation.py           # Backend model evaluation runner
│   └── requirements.txt
├── frontend/                   # React + Vite + Tailwind CSS + Recharts
├── training/
│   ├── download_dataset.py     # Downloads & remaps COCO128 to 6 classes
│   ├── validate.py             # Deduplication, validation & 70/20/10 split
│   ├── preprocessing.py        # Resizing, normalization & bbox previews
│   ├── augmentation.py         # Flip, rotate, brightness & mosaic previews
│   ├── train.py                # Standalone YOLO11 training script
│   ├── evaluate.py             # Standalone YOLO11 evaluation script
│   ├── dataset.yaml            # YOLO11 dataset configuration
│   └── Google_Colab_Training.ipynb
├── models/                     # Trained best.pt & pretrained yolo11n.pt
├── datasets/                   # train/val/test images & labels
└── outputs/                    # processed_videos/, screenshots/, reports/
```

---

## Installation & Setup

### 1. Python Backend Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

### 2. Frontend Environment
```powershell
cd frontend
npm install
cd ..
```

### 3. Prepare Custom 6-Class Dataset
```powershell
.\.venv\Scripts\python.exe training\download_dataset.py
.\.venv\Scripts\python.exe training\validate.py
.\.venv\Scripts\python.exe training\preprocessing.py
.\.venv\Scripts\python.exe training\augmentation.py
```

### 4. Train & Evaluate Custom YOLO11 Model
Run locally (CPU or CUDA GPU):
```powershell
.\.venv\Scripts\python.exe training\train.py --model yolo11n.pt --epochs 10 --batch 8 --imgsz 640
.\.venv\Scripts\python.exe training\evaluate.py --split test
```
Or use `training/Google_Colab_Training.ipynb` on a free Colab T4 GPU, download `best.pt`, and upload it in the **Custom Model Training** page (or place it at `models/best.pt`).

### 5. Run the Application
Start the Flask backend:
```powershell
.\.venv\Scripts\python.exe backend\app.py
```
In a second terminal, start the React frontend:
```powershell
cd frontend
npm run dev
```
Open `http://localhost:5173` in your browser.
