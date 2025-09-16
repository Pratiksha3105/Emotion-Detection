from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64
from tensorflow.keras.models import load_model
from PIL import Image
import io

# Load face detection model
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Load trained emotion detection model
model = load_model("Emotion_Detection.h5")

# Define emotion labels
emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise", "Unknown"]

app = Flask(__name__)

# 🎥 Detect emotion from image
def detect_emotion(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    results = []
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y + h, x:x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_gray = roi_gray.astype('float32') / 255.0
        roi_gray = np.reshape(roi_gray, (1, 48, 48, 1))

        predictions = model.predict(roi_gray)
        max_index = min(np.argmax(predictions[0]), len(emotion_labels) - 1)
        confidence = np.max(predictions[0])

        if confidence > 0.5:
            emotion = emotion_labels[max_index]
        else:
            emotion = "Unknown"

        results.append({"emotion": emotion, "confidence": round(float(confidence), 2)})

    return results


# 🎯 Homepage route
@app.route("/")
def index():
    return render_template("index.html")


# 📸 Process image upload
@app.route("/upload", methods=["POST"])
def upload_image():
    file = request.files["file"]
    if not file:
        return jsonify({"error": "No file uploaded"})

    image = np.array(Image.open(file))
    results = detect_emotion(image)
    return jsonify({"results": results})


# 📷 Process webcam image
@app.route("/webcam", methods=["POST"])
def webcam_image():
    data = request.json["image"]
    img_data = base64.b64decode(data.split(",")[1])
    image = np.array(Image.open(io.BytesIO(img_data)))

    results = detect_emotion(image)
    return jsonify({"results": results})


if __name__ == "__main__":
    app.run(debug=True)
