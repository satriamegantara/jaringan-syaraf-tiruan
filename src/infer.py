"""Inference script for digit classifier and simple assembly of readings.

Usage:
python src/infer.py --model models/best.h5 --image example_crop.png

This script assumes you have a trained digit classifier that accepts 64x64 RGB inputs.
For full-meter images, you need to detect/segment digit crops first; see `utils.detect_digit_boxes` for a simple heuristic.
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
import cv2
from src.utils import preprocess_crop, detect_digit_boxes


def load_model(model_path):
    return tf.keras.models.load_model(model_path)


def predict_crop(model, img_path):
    arr = preprocess_crop(img_path, target_size=(64,64))
    pred = model.predict(np.expand_dims(arr, axis=0))
    return int(pred.argmax(axis=1)[0]), float(pred.max())


def infer_from_full_image(model, image_path):
    # detect candidate digit boxes using simple CV heuristic
    boxes = detect_digit_boxes(str(image_path))
    if not boxes:
        print('No boxes detected by heuristic. Consider annotation-based cropping or more advanced detector.')
        return ''
    # crop, predict and assemble left-to-right
    boxes_sorted = sorted(boxes, key=lambda b: b[0])
    digits = []
    confidences = []
    for i,(x,y,w,h) in enumerate(boxes_sorted):
        img = Image.open(image_path).convert('RGB')
        crop = img.crop((x,y,x+w,y+h)).resize((64,64))
        crop.save(f'results/crop_{i}.png')
        d,conf = predict_crop(model, f'results/crop_{i}.png')
        digits.append(str(d))
        confidences.append(conf)
    reading = ''.join(digits)
    return reading, confidences


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--image', required=True)
    args = parser.parse_args()

    model = load_model(args.model)
    p = Path(args.image)
    # If input is a full image, try to detect boxes; if it's a crop, directly predict
    try:
        reading, confs = infer_from_full_image(model, p)
        print('Reading:', reading)
        print('Confidences:', confs)
    except Exception as e:
        # fallback: try as single crop
        label, conf = predict_crop(model, args.image)
        print('Single crop prediction:', label, 'conf', conf)
