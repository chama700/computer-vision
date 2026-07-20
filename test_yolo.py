"""Test YOLO object detection on an image, a FOLDER of images, or a webcam.

Usage:
    python3 test_yolo.py <image_path>       # single image
    python3 test_yolo.py <folder>           # every image in the folder
    python3 test_yolo.py webcam             # live webcam (press 'q' to quit)

Annotated copies are saved next to each input as <name>_detected.jpg.
"""
import sys, os, glob
from ultralytics import YOLO

# Pretrained on COCO (80 everyday classes) — best choice for general images.
model = YOLO("yolov8n.pt")
arg = sys.argv[1] if len(sys.argv) > 1 else "images/bus.jpg"

def run_one(img):
    res = model.predict(img, conf=0.25, verbose=False)[0]
    names = [model.names[int(b.cls[0])] for b in res.boxes]
    print(f"\n{img}: {len(res.boxes)} objects -> {names}")
    out = os.path.splitext(img)[0] + "_detected.jpg"
    res.save(filename=out)
    print(f"  saved {out}")

if arg == "webcam":
    # Streams from camera 0; a window opens with live boxes.
    model.predict(source=0, show=True, conf=0.25)
elif os.path.isdir(arg):
    files = sorted(f for ext in ("jpg", "jpeg", "png", "bmp")
                   for f in glob.glob(os.path.join(arg, f"*.{ext}")))
    if not files:
        sys.exit(f"No images found in folder: {arg}")
    print(f"Processing {len(files)} images from {arg}")
    for f in files:
        run_one(f)
elif os.path.isfile(arg):
    run_one(arg)
else:
    sys.exit(f"Not found: {arg}")
