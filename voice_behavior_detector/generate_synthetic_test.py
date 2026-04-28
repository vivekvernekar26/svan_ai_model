import os
import subprocess
try:
    from gtts import gTTS
except ImportError:
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "gTTS"])
    from gtts import gTTS

texts_real = [
    "Hello, how are you today? I am a human speaker.",
    "This is my original voice with all my specific natural inflections."
]
texts_fake = [
    "WARNING. THIS IS A SYNTHETICALLY GENERATED VOICE.",
    "BEHAVIOR PATTERN ANOMALY DETECTED. SPOOF IN PROGRESS."
]

os.makedirs("data", exist_ok=True)
print("Generating 'real' samples...")
for i, txt in enumerate(texts_real):
    tts = gTTS(txt, lang='en', tld='com')
    tts.save(f"data/real_{i}.mp3")

print("Generating 'fake' / 'synthetic' samples...")
for i, txt in enumerate(texts_fake):
    # Using a different Top-Level Domain (TLD) to get a distinctly different voice for 'fake'
    tts = gTTS(txt, lang='en', tld='co.uk')
    tts.save(f"data/fake_{i}.mp3")

print("Synthetic and 'real' samples successfully generated in 'data/' directory.")
