"""Helper utilities: simple preprocessing and a heuristic detector for digit boxes.

These are intentionally simple to be educational. For production, replace the detector with
an annotation-driven loader or an object detector (YOLO/Detectron) for robust digit localization.
"""
from PIL import Image
import numpy as np
import cv2


def preprocess_crop(path_or_pil, target_size=(64,64)):
    if isinstance(path_or_pil, str):
        img = Image.open(path_or_pil).convert('RGB')
    else:
        img = path_or_pil.convert('RGB')
    img = img.resize(target_size)
    arr = np.array(img).astype('float32') / 255.0
    return arr


def detect_digit_boxes(image_path, min_area=200, max_area=10000):
    """A simple contour-based heuristic to find rectangular regions (digits).
    Returns list of (x,y,w,h). It may produce false positives; use annotations when available.
    """
    img = cv2.imread(image_path)
    if img is None:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 11, 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    morph = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    h_img, w_img = gray.shape
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        area = w*h
        # heuristics: filter by area and aspect ratio
        if area < min_area or area > max_area:
            continue
        ar = w/h
        if ar < 0.2 or ar > 1.5:
            continue
        # optionally expand box slightly
        pad = 2
        x2 = max(0, x-pad)
        y2 = max(0, y-pad)
        w2 = min(w_img - x2, w + pad*2)
        h2 = min(h_img - y2, h + pad*2)
        boxes.append((x2,y2,w2,h2))
    # Remove duplicates / overlapping boxes by simple non-max suppression-like step
    boxes_sorted = sorted(boxes, key=lambda b: b[0])
    filtered = []
    for b in boxes_sorted:
        if not any(iou(b, f) > 0.5 for f in filtered):
            filtered.append(b)
    return filtered


def iou(a, b):
    xa,ya,wa,ha = a
    xb,yb,wb,hb = b
    xa2, ya2 = xa+wa, ya+ha
    xb2, yb2 = xb+wb, yb+hb
    xi1, yi1 = max(xa, xb), max(ya, yb)
    xi2, yi2 = min(xa2, xb2), min(ya2, yb2)
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    inter = (xi2 - xi1) * (yi2 - yi1)
    union = wa*ha + wb*hb - inter
    return inter / union
