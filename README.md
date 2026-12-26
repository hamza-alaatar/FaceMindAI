<p align="center"><img src="assets/facemind.png" alt="FaceMindAI logo" width="140"></p>

# FaceMindAI

**AI-Powered Real-Time Face Recognition and Multi-Person Tracking System**

![Version](https://img.shields.io/badge/version-1.0.0-2563eb)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows-0078D4)
![ONNX](https://img.shields.io/badge/AI-ONNX-005CED)

## Overview

FaceMindAI is a Python desktop application for real-time face detection, face recognition, identity management and multi-person tracking. It combines deep learning models with a graphical interface for an educational computer vision demonstration.

## Key Features

- Real-time face detection and recognition
- Multi-person tracking and identity management
- Face enrollment and local SQLite storage
- Live performance monitoring
- CSV data export
- PySide6 desktop interface
- Windows executable build support

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python 3.10 | Application development |
| OpenCV | Computer vision and model inference |
| YuNet | Face detection |
| SFace | Face recognition |
| ONNX | Model format |
| PySide6 | Desktop interface |
| NumPy | Numerical processing |
| SQLite | Local data storage |
| PyInstaller | Windows application packaging |

## System Architecture

```mermaid
flowchart TD
    A[Camera input] --> B[YuNet face detection]
    B --> C[SFace feature extraction]
    C --> D[Identity matching]
    E[(Local SQLite database)] <--> D
    D --> F[Tracking and identity display]
    F --> G[Desktop interface]
```

*Conceptual processing pipeline.*

## Getting Started

### Requirements

- Windows PC
- Python 3.10
- Compatible camera

### Installation

Open Command Prompt and run:

```cmd
git clone https://github.com/hamza-alaatar/FaceMindAI.git
cd FaceMindAI
py -3.10 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python facemind_v10.py
```

The ONNX models are included in the `models/` directory. A clean installation from this repository has not yet been verified.

## Project Structure

```text
FaceMindAI/
├── assets/
├── core/
│   └── face_engine.py
├── database/
│   └── face_store.py
├── licenses/
├── models/
│   ├── sface.onnx
│   └── yunet.onnx
├── facemind_v09.py
├── facemind_v10.py
├── recognition_test.py
└── requirements.txt
```

## Windows Executable

To build the Windows executable, run `FaceMind_EXE_Olustur.bat`. Keep the entire generated distribution folder together; the executable is not designed to be moved alone. A downloadable release has not yet been published.

## Privacy and Limitations

- Personal biometric records are excluded from the repository.
- Only enroll or recognize people with their informed consent.
- Database encryption and liveness detection are not implemented.
- Recognition at three meters and 24-sample enrollment have not been validated.
- This is an educational prototype, not a security-critical authentication system.

## Model Credits and Licenses

- [YuNet – OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- [SFace – OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)

Third-party model licenses are provided in `licenses/`. These licenses do not automatically apply to the project's own source code.

## Developer

**Hamza Alaatar** · Artificial Intelligence Engineering

[GitHub Profile](https://github.com/hamza-alaatar)

---

**FaceMindAI v1.0.0 | Presentation Edition**
