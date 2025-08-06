import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

# Load the trained model
model = load_model("emotion_model.h5")

# Emotion labels in the same order as your training folders
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def predict_emotion_from_image(image_path):
    # Load image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Failed to load image.")
        return

    # Resize and normalize
    img = cv2.resize(img, (48, 48))
    img = img / 255.0
    img = np.reshape(img, (1, 48, 48, 1))

    # Predict
    prediction = model.predict(img)
    emotion_idx = np.argmax(prediction)
    emotion = emotion_labels[emotion_idx]

    print(f"Predicted Emotion: {emotion}")
    return emotion
