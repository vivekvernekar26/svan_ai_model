from gtts import gTTS
import torch
import warnings
warnings.filterwarnings("ignore")
from wav2vec_detector import Wav2Vec2DeepfakeDetector, process_audio
from transformers import pipeline

transcript = "I don’t know why… but everything feels heavy today. Even the smallest things are draining me. I tried to act normal, but inside, I just feel… empty."

print(f"Transcript: {transcript}\n")

# 1. EMOTION / SENTIMENT DETECTION (TEXT)
print("--- 1. Text Emotion Analysis ---")
print("Loading NLP Emotion detection model...")
try:
    # This model specifically detects exact emotions (sadness, joy, anger, fear, etc)
    emotion_classifier = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base")
    emotion_result = emotion_classifier(transcript)
    print(f"Detected Emotional State: {emotion_result[0]['label'].upper()} (Confidence: {emotion_result[0]['score']:.2f})")
except Exception as e:
    print(f"Could not run NLP emotion analysis: {e}")

# 2. AUDIO DEEPFAKE DETECTION (Our Trained Audio Model)
print("\n--- 2. Deepfake Identity Detection (Audio) ---")
audio_file = "emotional_test.mp3"
print(f"Generating synthetic Text-to-Speech audio for the transcript -> {audio_file}...")
gTTS(transcript, lang='en').save(audio_file)

print("Loading our trained Wav2Vec Deepfake model...")
detector = Wav2Vec2DeepfakeDetector()
try:
    detector.wav2vec2.load_state_dict(torch.load("kannada_finetuned_asv19.pt", map_location='cpu'))
    print("Locked onto our custom trained model weights.")
except Exception as e:
    print(f"Base model loaded: {e}")

detector.eval()
input_values = process_audio(audio_file, detector.feature_extractor).unsqueeze(0)
with torch.no_grad():
    logits = detector(input_values)
    prediction = torch.argmax(logits, dim=-1).item()

# 0 is our 'Genuine' mapping constraint, 1 is our 'Spoofed/Anomalous' constraint
behavior = "Genuine Human Voice Structure" if prediction == 0 else "Synthetic Spoof / AI Voice Detected"
print(f"Trained Deepfake Model Audio Prediction: {behavior}")

print("\n--- CONCLUSION ---")
print("The deepfake model measures the physical soundwaves to detect AI generation (spoofing).")
print("The NLP pipeline reads the text directly to interpret the psychological/emotional state.")
