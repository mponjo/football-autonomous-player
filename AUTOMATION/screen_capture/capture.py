"""Turning live frames into images Claude can look at, and saving evidence."""
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
SHOTS = ROOT / "SCREENSHOTS"


def with_grid(frame):
    """Draw a 10 x 10 grid labelled in screen fractions, for reading positions."""
    image = frame.copy()
    height, width = image.shape[:2]
    for i in range(1, 10):
        x, y = width * i // 10, height * i // 10
        cv2.line(image, (x, 0), (x, height), (0, 255, 255), 1)
        cv2.line(image, (0, y), (width, y), (0, 255, 255), 1)
        cv2.putText(image, f".{i}", (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        cv2.putText(image, f".{i}", (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    return image


def to_jpeg(frame, quality=80):
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode the picture")
    return data.tobytes()


def save(frame, label):
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:40]
    path = SHOTS / f"{time.strftime('%Y%m%d-%H%M%S')}_{safe}.jpg"
    path.write_bytes(to_jpeg(frame, 85))
    return path
