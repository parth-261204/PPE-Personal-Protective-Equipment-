"""
PPE Model Training Script
=========================
Downloads a PPE dataset and trains a YOLOv8n model, then saves best.pt
into this project folder so you can immediately run ppe_alarm.py.

Two ways to get the dataset (choose ONE):
──────────────────────────────────────────
METHOD A  ← RECOMMENDED (no API key needed)
  1. Open this URL in your browser:
     https://universe.roboflow.com/roboflow-universe-projects/personal-protective-equipment-vvvjq/dataset/3
  2. Click  "Download Dataset"
  3. Choose format → "YOLOv8"  then click "Continue"
  4. Click  "download zip to computer"
  5. Move the downloaded ZIP file into THIS project folder
  6. Run this script: python3 train.py
     → The script will find the ZIP automatically and start training.

METHOD B  (Roboflow API key)
  If you prefer the automatic download, paste your API key when prompted.
  Get a valid key at: https://app.roboflow.com → Settings → API Keys

Training time estimate (YOLOv8n, 30 epochs):
  Mac with Apple Silicon (M1/M2/M3) : ~25–45 minutes
  Mac with Intel CPU only            : ~1–3 hours
"""

import os
import sys
import glob
import shutil
import zipfile
from pathlib import Path

# ── Dependency check ─────────────────────────────────────────────────────────
try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] 'ultralytics' is not installed.")
    print("        Run:  python3 -m pip install ultralytics")
    sys.exit(1)


# ── Configuration ─────────────────────────────────────────────────────────────
YOLO_BASE_MODEL = "yolov8n.pt"  # Nano model – fastest to train
EPOCHS          = 30            # Training rounds (more = better accuracy, longer wait)
IMAGE_SIZE      = 640           # Input resolution in pixels


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Find or download the dataset
# ─────────────────────────────────────────────────────────────────────────────

def find_dataset_zip() -> Path | None:
    """Return the first PPE dataset ZIP found in the current folder, or None."""
    # Look for any zip file in the project directory
    zips = glob.glob("*.zip")
    if zips:
        return Path(zips[0])
    return None


def extract_zip(zip_path: Path) -> Path:
    """Extract the ZIP file and return the path to the extracted folder."""
    extract_dir = Path("dataset_extracted")
    extract_dir.mkdir(exist_ok=True)

    print(f"[1/3] Extracting {zip_path.name} …")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)

    print(f"[OK]  Extracted to: {extract_dir}/")
    return extract_dir


def find_data_yaml(search_root: Path) -> Path | None:
    """Recursively search for data.yaml inside the extracted dataset folder."""
    for yaml_file in search_root.rglob("data.yaml"):
        return yaml_file
    return None


def try_roboflow_download() -> Path | None:
    """
    Attempt to download the dataset via the Roboflow API.
    Returns the dataset location Path on success, or None on failure.
    """
    try:
        from roboflow import Roboflow
    except ImportError:
        print("[INFO] roboflow package not installed. Skipping API download.")
        print("       Run:  python3 -m pip install roboflow  (then try again)")
        return None

    print()
    print("Enter your Roboflow API key (or press Enter to skip and use METHOD A):")
    api_key = input("  API key: ").strip()

    if not api_key:
        return None

    try:
        rf = Roboflow(api_key=api_key)
        project = rf.workspace("roboflow-universe-projects") \
                    .project("personal-protective-equipment-vvvjq")
        dataset = project.version(3).download("yolov8")
        return Path(dataset.location)
    except Exception as e:
        print(f"\n[ERROR] Roboflow download failed: {e}")
        print("\nYour API key may be invalid or expired.")
        print("Please use METHOD A (browser download) instead.\n")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Train the model
# ─────────────────────────────────────────────────────────────────────────────

def train(data_yaml: Path) -> Path:
    """Train YOLOv8n on the given dataset and return the path to best.pt."""
    print()
    print(f"[2/3] Training YOLOv8n for {EPOCHS} epochs …")
    print("      This will take a while — check the progress bar below.")
    print()

    model = YOLO(YOLO_BASE_MODEL)   # Load pretrained YOLOv8n (transfer learning)

    results = model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=-1,                   # Auto batch size
        name="ppe_training",
        patience=10,                # Early stop if no improvement for 10 epochs
        verbose=False,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    return best_pt


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Save best.pt + show results
# ─────────────────────────────────────────────────────────────────────────────

def save_model(best_pt: Path) -> None:
    if not best_pt.exists():
        print(f"\n[ERROR] Could not find trained weights at: {best_pt}")
        print("        Check the runs/detect/ppe_training/weights/ folder manually.")
        sys.exit(1)

    shutil.copy(best_pt, "best.pt")
    print(f"\n[3/3] best.pt saved to project folder ✓")

    trained = YOLO("best.pt")
    class_names = list(trained.names.values())

    print()
    print("=" * 60)
    print("  TRAINING COMPLETE!")
    print("=" * 60)
    print(f"  Model   : best.pt")
    print(f"  Classes : {class_names}")
    print()
    print("  Now run the detection:")
    print("  →  python3 ppe_alarm.py")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  PPE YOLOv8 Training Script")
    print("=" * 60)

    data_yaml: Path | None = None
    api_dataset_path: Path | None = None

    # ── Check for existing ZIP in project folder ──────────────────────────
    zip_file = find_dataset_zip()

    if zip_file:
        print(f"\n[FOUND] Dataset ZIP detected: {zip_file.name}")
        print("        Using it for training (skipping download).\n")
        extracted = extract_zip(zip_file)
        data_yaml = find_data_yaml(extracted)

    else:
        # ── No ZIP found — guide the user ─────────────────────────────────
        print("""
No dataset ZIP found in this folder.

Choose how to get the dataset:
─────────────────────────────────────────────────────────────
  [A] Browser download (RECOMMENDED – no API key needed)
      1. Open this link in your browser:
         https://universe.roboflow.com/roboflow-universe-projects/personal-protective-equipment-vvvjq/dataset/3
      2. Click "Download Dataset"
      3. Choose "YOLOv8" format → Continue
      4. Click "download zip to computer"
      5. Copy the ZIP into this project folder
      6. Run this script again: python3 train.py

  [B] Roboflow API key (automatic download)
      Requires a valid key from https://app.roboflow.com

─────────────────────────────────────────────────────────────
""")
        choice = input("Type A or B and press Enter: ").strip().upper()

        if choice == "A":
            print()
            print("Steps:")
            print("  1. Open → https://universe.roboflow.com/roboflow-universe-projects/personal-protective-equipment-vvvjq/dataset/3")
            print("  2. Download the ZIP (YOLOv8 format)")
            print("  3. Move the ZIP into this folder:")
            print(f"     {Path.cwd()}")
            print("  4. Run:  python3 train.py")
            sys.exit(0)

        elif choice == "B":
            api_dataset_path = try_roboflow_download()
            if api_dataset_path:
                data_yaml = find_data_yaml(api_dataset_path)
            else:
                print("\nFalling back to METHOD A. Download the ZIP and re-run this script.")
                sys.exit(1)

        else:
            print("[ERROR] Invalid choice. Please type A or B.")
            sys.exit(1)

    # ── Verify we have data.yaml ──────────────────────────────────────────
    if data_yaml is None:
        print("\n[ERROR] Could not find data.yaml inside the dataset folder.")
        print("        Make sure you downloaded the dataset in YOLOv8 format.")
        sys.exit(1)

    print(f"[OK]  data.yaml found: {data_yaml}")

    # ── Train ─────────────────────────────────────────────────────────────
    best_pt = train(data_yaml)

    # ── Save ──────────────────────────────────────────────────────────────
    save_model(best_pt)


if __name__ == "__main__":
    main()
