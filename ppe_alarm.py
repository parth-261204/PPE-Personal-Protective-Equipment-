"""
PPE Detection Alarm System
==========================
Detects missing Personal Protective Equipment (PPE) in a live webcam feed
using a YOLOv8 model (best.pt). Triggers an audio alarm and saves a
screenshot whenever any required PPE item is missing from the frame.

Requirements:
    pip install ultralytics opencv-python roboflow

First-time setup:
    python train.py     ← downloads dataset and creates best.pt
    python ppe_alarm.py ← runs the live detection

Usage:
    python ppe_alarm.py
    Press ESC to quit.

How REQUIRED_PPE works:
    The script reads class names directly from your trained best.pt model.
    It automatically ignores any class that starts with "no-" (e.g. no-helmet)
    since those are "violation" classes, not items to require.
    You can also manually override REQUIRED_PPE below if needed.
"""

import sys
import os
import time
import platform
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_PATH = "best.pt"          # Path to your trained YOLOv8 weights
WEBCAM_SOURCE = 0               # 0 = default webcam; change to 1, 2 … for others
CONFIDENCE_THRESHOLD = 0.25     # Minimum detection confidence (0–1)
ALARM_COOLDOWN_SEC = 5          # Seconds between consecutive alarm beeps
SCREENSHOT_DIR = "violations"   # Folder where violation screenshots are saved

# Leave this as None to auto-detect required PPE from the model's own class list.
# The script will automatically require every class that does NOT start with "no-".
# You can override this manually, e.g.:
#   REQUIRED_PPE = {"helmet", "vest", "gloves"}
REQUIRED_PPE = None             # None = auto-detect from model

# Display colours (BGR format for OpenCV)
COLOR_OK      = (0, 200, 0)    # Green  – all PPE present
COLOR_MISSING = (0, 0, 220)    # Red    – PPE missing
COLOR_TEXT    = (255, 255, 255) # White  – label text
COLOR_BOX     = (0, 165, 255)  # Orange – individual detection boxes


# ---------------------------------------------------------------------------
# Cross-platform audio alarm
# ---------------------------------------------------------------------------

def play_beep() -> None:
    """
    Play a short beep sound.
    - Windows : uses the built-in winsound module (no extra install needed).
    - macOS   : calls the system 'afplay' command with the built-in Ping sound.
    - Linux   : prints the terminal bell character as a fallback.
    """
    system = platform.system()

    if system == "Windows":
        import winsound
        # Frequency 1000 Hz, duration 500 ms
        winsound.Beep(1000, 500)

    elif system == "Darwin":  # macOS
        # /System/Library/Sounds/ contains built-in sounds (Ping, Basso, etc.)
        ping = "/System/Library/Sounds/Ping.aiff"
        if Path(ping).exists():
            os.system(f"afplay {ping} &")   # '&' keeps it non-blocking
        else:
            print("\a", end="", flush=True)  # Terminal bell fallback

    else:  # Linux / other
        print("\a", end="", flush=True)      # Terminal bell


# ---------------------------------------------------------------------------
# Screenshot helper
# ---------------------------------------------------------------------------

def save_screenshot(frame, missing_items: set) -> None:
    """
    Save a timestamped screenshot of the violation frame.

    Args:
        frame       : The OpenCV frame (numpy array) to save.
        missing_items : Set of PPE item names that were not detected.
    """
    Path(SCREENSHOT_DIR).mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    missing_str = "_".join(sorted(missing_items))
    filename = f"{SCREENSHOT_DIR}/violation_{timestamp}_{missing_str}.jpg"

    cv2.imwrite(filename, frame)
    print(f"[ALERT] Screenshot saved → {filename}")


# ---------------------------------------------------------------------------
# Overlay helpers
# ---------------------------------------------------------------------------

def draw_detection_boxes(frame, results) -> None:
    """
    Draw bounding boxes and class labels for every detected PPE item.

    Args:
        frame   : The OpenCV frame to draw on (modified in-place).
        results : YOLO results object from model(frame).
    """
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label  = results[0].names[cls_id]
        conf   = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Draw the bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BOX, 2)

        # Draw the label badge
        badge_text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), COLOR_BOX, -1)
        cv2.putText(frame, badge_text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1, cv2.LINE_AA)


def draw_status_banner(frame, missing_items: set) -> None:
    """
    Draw a status banner at the top of the frame:
    - Green banner  → all PPE detected (safe).
    - Red banner    → lists the missing PPE items.

    Args:
        frame         : The OpenCV frame to draw on (modified in-place).
        missing_items : Set of PPE item names that were not detected.
    """
    height, width = frame.shape[:2]
    banner_h = 60

    if not missing_items:
        # ── All PPE present ──────────────────────────────────────────────
        cv2.rectangle(frame, (0, 0), (width, banner_h), COLOR_OK, -1)
        cv2.putText(frame, "✓  ALL PPE DETECTED  –  SAFE",
                    (12, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, COLOR_TEXT, 2, cv2.LINE_AA)

    else:
        # ── PPE missing ──────────────────────────────────────────────────
        cv2.rectangle(frame, (0, 0), (width, banner_h), COLOR_MISSING, -1)

        missing_str = ", ".join(sorted(missing_items)).upper()
        warning_text = f"⚠  MISSING: {missing_str}"

        # Scale font so it fits within the banner width
        font_scale = 0.75
        (tw, _), _ = cv2.getTextSize(warning_text, cv2.FONT_HERSHEY_SIMPLEX,
                                     font_scale, 2)
        if tw > width - 20:
            font_scale = font_scale * (width - 20) / tw

        cv2.putText(frame, warning_text, (12, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    COLOR_TEXT, 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main detection loop
# ---------------------------------------------------------------------------

def main() -> None:
    # ── Load model ──────────────────────────────────────────────────────────
    if not Path(MODEL_PATH).exists():
        print(f"[ERROR] Model file '{MODEL_PATH}' not found. "
              "Place best.pt in the same folder as this script.")
        sys.exit(1)

    print(f"[INFO] Loading model from '{MODEL_PATH}' …")
    model = YOLO(MODEL_PATH)

    all_classes = [name.lower() for name in model.names.values()]
    print(f"[INFO] Model loaded. All classes: {all_classes}")

    # Auto-detect REQUIRED_PPE if not manually set:
    # Require every class that is a positive PPE item (excludes "no-helmet" etc.)
    global REQUIRED_PPE
    if REQUIRED_PPE is None:
        REQUIRED_PPE = {cls for cls in all_classes if not cls.startswith("no-")}
        print(f"[INFO] Required PPE (auto-detected): {sorted(REQUIRED_PPE)}")
    else:
        print(f"[INFO] Required PPE (manual override): {sorted(REQUIRED_PPE)}")

    # ── Open webcam ─────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(WEBCAM_SOURCE)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open webcam (source={WEBCAM_SOURCE}).")
        sys.exit(1)

    print(f"[INFO] Webcam opened (source={WEBCAM_SOURCE}). Press ESC to quit.")

    # Timestamp of the last beep so we respect ALARM_COOLDOWN_SEC
    last_alarm_time = 0.0

    # Track whether the very first violation screenshot has been saved this
    # alarm cycle (avoids filling disk with duplicate shots every frame).
    last_screenshot_time = 0.0

    # ── Frame loop ──────────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to read frame from webcam. Retrying …")
            time.sleep(0.1)
            continue

        # ── Run inference ────────────────────────────────────────────────
        results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)

        # Collect the names of every PPE item detected this frame
        detected_classes: set[str] = set()
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            class_name = results[0].names[cls_id].lower()
            detected_classes.add(class_name)

        # Which required items are absent?
        missing_items = REQUIRED_PPE - detected_classes

        # ── Draw overlays ────────────────────────────────────────────────
        draw_detection_boxes(frame, results)
        draw_status_banner(frame, missing_items)

        now = time.time()

        # ── Alarm + screenshot logic ─────────────────────────────────────
        if missing_items:
            # Play alarm if cooldown has elapsed
            if now - last_alarm_time >= ALARM_COOLDOWN_SEC:
                play_beep()
                last_alarm_time = now
                print(f"[ALERT] Missing PPE: {', '.join(sorted(missing_items))}")

            # Save one screenshot per alarm cycle
            if now - last_screenshot_time >= ALARM_COOLDOWN_SEC:
                save_screenshot(frame, missing_items)
                last_screenshot_time = now

        # ── Show window ──────────────────────────────────────────────────
        cv2.imshow("PPE Detection – Press ESC to Quit", frame)

        # ESC key (key code 27) exits the loop
        if cv2.waitKey(1) & 0xFF == 27:
            print("[INFO] ESC pressed. Exiting …")
            break

    # ── Clean up ─────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
