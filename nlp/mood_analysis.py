from transformers import pipeline

classifier = pipeline("sentiment-analysis")

def analyze_text_mood(text):
    result = classifier(text)[0]
    label = result['label']
    return label.lower()
