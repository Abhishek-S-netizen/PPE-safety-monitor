# PPE Safety Monitor

A Personal Protective Equipment (PPE) compliance detection system for construction sites, built with YOLO11n and Streamlit. The application analyzes uploaded images and videos to identify compliant safety gear and flag workplace safety violations.

## Features

- **Image Detection**: Upload JPG or PNG images with configurable confidence thresholds and inference resolutions (640 to 1280 px). Displays annotated bounding boxes, a compliance summary, and per-detection confidence scores.
- **Video Stream Detection**: Upload video files (MP4, AVI, MOV, MKV) for frame-by-frame analysis with adjustable confidence thresholds, frame skipping for faster playback, live FPS tracking, and real-time violation alerts.
- **Model Overview**: Displays architecture details, benchmark metrics, and the monitored class taxonomy inside the app.

## Monitored Classes

The model detects 14 classes grouped into three categories:

- **Compliant PPE**: Gloves, Goggles, Hardhat, Mask, Safety Vest
- **Violations**: NO-Gloves, NO-Goggles, NO-Hardhat, NO-Mask, NO-Safety Vest, Fall-Detected
- **Auxiliary**: Person, Safety Cone, Ladder

## Model Summary

- **Architecture**: YOLO11n
- **Dataset**: Roboflow Personal Protective Equipment Combined Model (44,000 images, 25 epochs)
- **Metrics**: 69.5% Precision, 81.5% Recall, 76.8% mAP@0.5, 49.1% mAP@0.5:0.95

## Project Structure

- `app.py` - Streamlit web application for image and video inference.
- `ConstructionSiteSafetyFull_GTFinalProject.ipynb` - Notebook used to train the model on the full 44,000-image dataset.
- `ConstructionSiteSafetyShortened_GTFinalProject.ipynb` - Notebook used to train on a 6,000-image subset for faster experimentation.
- `requirements.txt` - Required Python packages.

## Installation and Usage

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd PPE-safety-monitor
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure model weights path (if needed):
   In `app.py`, update `MODEL_PATH` (for example, to `"YOLO_PPE_Full.pt"`). If the weights file is not present locally, the app automatically downloads it from Google Drive on first launch.

4. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
