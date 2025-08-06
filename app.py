# Emotion-Aware Music Recommender (No DeepFace, No moviepy)

import streamlit as st
import cv2
import numpy as np
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
from transformers import pipeline
import tempfile
import os
from fer import FER
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Load Spotify credentials from environment
client_id = os.getenv("SPOTIPY_CLIENT_ID")
client_secret = os.getenv("SPOTIPY_CLIENT_SECRET")

# Setup Spotify client
sp = spotipy.Spotify(auth_manager=SpotifyClientCredentials(
    client_id=client_id,
    client_secret=client_secret
))

# Hugging Face model for emotion detection from text
text_emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    return_all_scores=False,  # top result
    device=-1  # CPU
)

# Recommend top 5 songs based on detected emotion
def recommend_songs(emotion, language):
    query = f"{emotion} songs in {language}"
    results = sp.search(q=query, limit=10, type='track')
    links = []
    for track in results['tracks']['items']:
        name = f"{track['name']} by {track['artists'][0]['name']}"
        url = track['external_urls']['spotify']
        links.append((name, url))
    return links

# Detect emotion from still image (Webcam)
def detect_emotion_from_image(image):
    detector = FER()
    result = detector.top_emotion(image)
    if result:
        emotion, score = result
        return emotion, score
    else:
        return None, None

# ---------- Streamlit App ----------
st.set_page_config(page_title="Emotion-Aware Music Recommender")
st.title("🎵 Emotion-Aware Music Recommender")
language = st.selectbox(
    "Select your preferred language for songs:",
    ["English", "Hindi", "Telugu", "Tamil", "Kannada"]
)

option = st.radio("Choose input method:", ["Detect from Webcam", "Enter a Prompt"])

if option == "Detect from Webcam":
    st.info("Use your webcam to capture your current emotion.")

    file = st.camera_input("📸 Take a photo")

    if file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(file.read())
        tfile.flush()
        img = cv2.imread(tfile.name)

        if img is not None:
            emotion, score = detect_emotion_from_image(img)

            if emotion:
                st.image(img, channels="BGR", caption=f"Detected Emotion: {emotion} ({score:.2f})")
                st.success(f"Detected Emotion: {emotion}")

                songs = recommend_songs(emotion, language)
                st.write(f"🎧 Top Songs in {language} for emotion '{emotion}':")
                for name, url in songs:
                    st.markdown(f"[{name}]({url})")
            else:
                st.warning("Couldn't detect any emotion. Try retaking the photo.")
        else:
            st.error("Error loading the image.")

elif option == "Enter a Prompt":
    user_prompt = st.text_input("Describe how you feel (e.g. 'I'm feeling a bit down today')")
    if st.button("Analyze Emotion & Recommend") and user_prompt:
        result = text_emotion_classifier(user_prompt)
        emotion = result[0]['label']
        st.success(f"Detected Emotion: {emotion}")

        songs = recommend_songs(emotion, language)
        st.write(f"🎧 Top Songs in {language} for emotion '{emotion}':")
        for name, url in songs:
            st.markdown(f"[{name}]({url})")
