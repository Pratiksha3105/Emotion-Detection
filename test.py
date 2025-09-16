import cv2
import numpy as np
import json
import tkinter as tk
from tkinter import Label
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model

# Load face detection model
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Load the trained emotion detection model
model = load_model("Emotion_Detection.h5")

# ✅ Load class indices dynamically
with open("class_indices.json", "r") as f:
    class_indices = json.load(f)

# Get emotion labels based on training order
emotion_labels = [k for k, v in sorted(class_indices.items(), key=lambda item: item[1])]
print("Loaded class labels:", emotion_labels)

# Initialize GUI
root = tk.Tk()
root.title("Emotion Detector")
root.geometry("700x550")
root.configure(bg="#f0f0f0")

# Webcam Label
video_label = Label(root, bg="#f0f0f0")
video_label.pack(pady=10)

# Emotion Label
emotion_text = Label(root, text="Detecting...", font=("Arial", 16, "bold"), fg="#333", bg="#f0f0f0")
emotion_text.pack()

# Start Webcam
cap = cv2.VideoCapture(0)  # Change index to 1 or 2 if needed
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Error: Unable to access camera.")
    exit()
else:
    print("✅ Camera successfully opened!")


# 🎥 Main Emotion Detection Function
def detect_emotion():
    ret, frame = cap.read()
    if not ret:
        emotion_text.config(text="Camera Error")
        return

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    if len(faces) == 0:
        emotion_text.config(text="No face detected")
    else:
        for (x, y, w, h) in faces:
            roi_gray = gray[y:y + h, x:x + w]
            roi_gray = cv2.resize(roi_gray, (48, 48))
            
            # Normalize and reshape image correctly
            roi_gray = roi_gray.astype('float32') / 255.0
            roi_gray = np.reshape(roi_gray, (1, 48, 48, 1))

            # ✅ Debugging Info
            print("ROI Shape:", roi_gray.shape)

            # Predict emotion
            predictions = model.predict(roi_gray)
            print("Predictions:", predictions)

            # Get highest probability and its index
            max_index = np.argmax(predictions[0])
            confidence = np.max(predictions[0])

            # Check confidence threshold
            if confidence > 0.5:  # Adjust threshold if needed
                emotion = emotion_labels[max_index]
            else:
                emotion = "Unknown"

            # Display detected emotion
            emotion_text.config(text=f"Emotion: {emotion}")

            # Draw rectangle and label on face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # Convert frame for GUI display
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame)
    img = ImageTk.PhotoImage(img)
    video_label.imgtk = img
    video_label.configure(image=img)
    video_label.after(10, detect_emotion)


# Start emotion detection
detect_emotion()
root.mainloop()

# Release the camera and close all windows properly
cap.release()
cv2.destroyAllWindows()
