# Pretrained Model Instructions

The system uses two production-grade deep-learning models from the
**official OpenCV Zoo** (https://github.com/opencv/opencv_zoo). Both are
already downloaded into this folder on this machine. If you clone the
project elsewhere, download them once:

## 1. Face Detection — YuNet (CNN, ~232 KB)

- File: `face_detection_yunet_2023mar.onnx`
- Download:
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
- Used by: `modules/face_detection.py` via `cv2.FaceDetectorYN`
- Output per face: bounding box + **5 landmarks** (both eyes, nose tip,
  both mouth corners) + confidence score.
- Speed: real-time on a laptop CPU (~5-15 ms/frame at 640x480).

## 2. Face Recognition — SFace (CNN, ~37 MB)

- File: `face_recognition_sface_2021dec.onnx`
- Download:
  https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
- Used by: `modules/face_recognition.py` via `cv2.FaceRecognizerSF`
  - `alignCrop(frame, detection_row)` aligns the face using the 5
    landmarks to a canonical 112x112 crop
  - `feature(aligned)` produces a **128-dimensional embedding**
- The published verification threshold (cosine similarity) is
  **0.363** — pairs above it are the same person, per the OpenCV Zoo
  evaluation. This value is set in `config.py:RECOGNITION_THRESHOLD`.

## Automatic download (PowerShell)

```powershell
$dst = "models"
Invoke-WebRequest "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" -OutFile "$dst\face_detection_yunet_2023mar.onnx"
Invoke-WebRequest "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx" -OutFile "$dst\face_recognition_sface_2021dec.onnx"
```

## Verification

```powershell
python -c "import cv2; print(cv2.FaceRecognizerSF.create('models/face_recognition_sface_2021dec.onnx',''))"
```

If a model file is missing, the app shows a clear error instead of
silently degrading; face detection falls back to OpenCV's Haar cascade
when only YuNet is absent.
