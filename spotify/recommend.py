# Imports
import spotipy
from dotenv import load_dotenv
from spotipy.oauth2 import SpotifyClientCredentials
import os

load_dotenv()

# Spotify API credentials
client_id = os.getenv("SPOTIPY_CLIENT_ID")
client_secret = os.getenv("SPOTIPY_CLIENT_SECRET")
# Spotify auth
sp = spotipy.Spotify(auth_manager=SpotifyClientCredentials(client_id, client_secret))

# Main function: get top 10 tracks based on emotion or prompt
def get_recommendations(emotion_or_prompt, language):
    query = f"{emotion_or_prompt} songs in {language}"
    results = sp.search(q=query, type='track', limit=10)
    tracks = []
    for item in results['tracks']['items']:
        track = f"{item['name']} by {item['artists'][0]['name']}"
        url = item['external_urls']['spotify']
        tracks.append((track, url))
    return tracks

