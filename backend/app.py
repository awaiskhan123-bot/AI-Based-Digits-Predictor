import os

import cv2
import numpy as np
import tensorflow as tf

from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image


# ==========================================
# APP CONFIG
# ==========================================

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DIGIT_MODEL_PATH = os.path.join(BASE_DIR, "models", "mnist_cnn.keras")
LETTER_MODEL_PATH = os.path.join(BASE_DIR, "models", "emnist_letters_cnn.keras")

# EMNIST Letters model output index 0 -> 'A', 1 -> 'B', ... 25 -> 'Z'
LETTER_LABELS = [chr(ord("A") + i) for i in range(26)]

MIN_CONTOUR_AREA = 40   # ignore tiny noise specks left on the canvas
PADDING = 20            # extra pixels kept around each character before resizing
LETTER_CONFIDENCE_MARGIN = 0.0  # how much more confident letters must be to "win"


# ==========================================
# LOAD MODELS
# ==========================================

print("Loading CNN models...")

digit_model = tf.keras.models.load_model(DIGIT_MODEL_PATH)
print(f"  Digit model loaded from {DIGIT_MODEL_PATH}")

letter_model = None
if os.path.exists(LETTER_MODEL_PATH):
    letter_model = tf.keras.models.load_model(LETTER_MODEL_PATH)
    print(f"  Letter model loaded from {LETTER_MODEL_PATH}")
else:
    print("  Letter model not found -> letter recognition disabled.")
    print(f"  Expected at: {LETTER_MODEL_PATH}")

print("Models ready.")


# ==========================================
# HOME / HEALTH CHECK
# ==========================================

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "DeepVision CNN API is running!",
        "letters_enabled": letter_model is not None,
    })


# ==========================================
# HELPERS
# ==========================================

def read_image_as_grayscale(file_storage):
    """Read an uploaded file into a single-channel (grayscale) numpy array."""
    image = Image.open(file_storage.stream).convert("L")
    return np.array(image, dtype="uint8")


def find_character_boxes(gray):
    """
    Threshold the canvas and return a bounding box for each separate
    stroke, ordered left-to-right the way the characters were drawn.
    """
    # The canvas is drawn white ink on a dark background, so a low
    # fixed threshold cleanly separates ink from background.
    _, binary = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    boxes = []
    for contour in contours:
        if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
            continue
        boxes.append(cv2.boundingRect(contour))  # (x, y, w, h)

    boxes.sort(key=lambda box: box[0])  # left-to-right reading order

    return boxes, binary


def prepare_roi(binary, box):
    """
    Crop a single character out of the binary canvas, pad it to a
    square (so resizing doesn't distort it), and resize to 28x28 to
    match what the models were trained on.
    """
    x, y, w, h = box

    x0 = max(x - PADDING, 0)
    y0 = max(y - PADDING, 0)
    x1 = min(x + w + PADDING, binary.shape[1])
    y1 = min(y + h + PADDING, binary.shape[0])

    roi = binary[y0:y1, x0:x1]

    side = max(roi.shape)
    square = np.zeros((side, side), dtype="uint8")
    y_off = (side - roi.shape[0]) // 2
    x_off = (side - roi.shape[1]) // 2
    square[y_off:y_off + roi.shape[0], x_off:x_off + roi.shape[1]] = roi

    resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)

    normalized = resized.astype("float32") / 255.0
    normalized = np.expand_dims(normalized, axis=-1)  # channel dim
    normalized = np.expand_dims(normalized, axis=0)   # batch dim

    return normalized


def classify_roi(roi):
    """
    Run a prepared ROI through the digit model, and through the letter
    model if one is loaded, and keep whichever prediction is more
    confident.
    """
    digit_probs = digit_model.predict(roi, verbose=0)[0]
    digit_index = int(np.argmax(digit_probs))
    digit_confidence = float(digit_probs[digit_index])

    best_character = str(digit_index)
    best_confidence = digit_confidence
    best_type = "digit"

    if letter_model is not None:
        letter_probs = letter_model.predict(roi, verbose=0)[0]
        letter_index = int(np.argmax(letter_probs))
        letter_confidence = float(letter_probs[letter_index])

        if letter_confidence > best_confidence + LETTER_CONFIDENCE_MARGIN:
            best_character = LETTER_LABELS[letter_index]
            best_confidence = letter_confidence
            best_type = "letter"

    return best_character, best_confidence, best_type


# ==========================================
# PREDICTION API
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({
                "status": "error",
                "message": "No image provided.",
            }), 400

        gray = read_image_as_grayscale(request.files["image"])

        boxes, binary = find_character_boxes(gray)

        if not boxes:
            return jsonify({
                "status": "error",
                "message": "No character detected. Please draw something first.",
            }), 400

        characters = []
        for box in boxes:
            roi = prepare_roi(binary, box)
            character, confidence, char_type = classify_roi(roi)

            characters.append({
                "character": character,
                "confidence": round(confidence * 100, 2),
                "type": char_type,
            })

        prediction = "".join(item["character"] for item in characters)

        return jsonify({
            "status": "success",
            "prediction": prediction,
            "characters": characters,
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e),
        }), 500


# ==========================================
# RUN SERVER
# ==========================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
    )