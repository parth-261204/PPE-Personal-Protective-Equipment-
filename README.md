# PPE Detection Alarm System 🦺

A real-time **Personal Protective Equipment (PPE) detection** system built with **YOLOv8** and **OpenCV**. It monitors a live webcam feed, detects missing PPE, triggers an audio alarm, and saves violation screenshots automatically.

---

## Demo

| All PPE Present | PPE Missing |
|---|---|
| ✅ Green banner — Safe | 🔴 Red banner — Alarm triggered |

---

## Features

- Real-time webcam detection using YOLOv8
- Detects 7 PPE classes: `Protective Helmet`, `Jacket`, `Glove`, `Eye Wear`, `Dust Mask`, `Protection Boots`, `Shield`
- Red warning banner listing all missing PPE items
- Audio alarm with 5-second cooldown (no repeated beeping every frame)
- Auto-saves timestamped violation screenshots to a `violations/` folder
- Works on Windows and macOS
- Press **ESC** to quit

---

## Project Structure

```
PPE-Detection/
├── ppe_alarm.py       # Main live detection script
├── train.py           # Dataset download + YOLOv8 training script
├── requirements.txt   # Python dependencies
└── README.md
```

---

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the model weights

Download `best.pt` and place it in the project folder:
- The model is trained on 7 PPE classes using YOLOv8

### 4. Run live detection
```bash
python ppe_alarm.py        # Mac/Linux
python ppe_alarm.py        # Windows
```

Press **ESC** to stop.

---

## Train Your Own Model

If you want to train on your own dataset:

```bash
python train.py
```

Follow the on-screen instructions to download a free PPE dataset from Roboflow and train YOLOv8n automatically.

---

## Requirements

- Python 3.11+
- Webcam
- See `requirements.txt` for all packages

---

## Tech Stack

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)
- Python 3.11
