import torch
import torch.nn as nn
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification
import librosa
import numpy as np

class Wav2Vec2DeepfakeDetector(nn.Module):
    def __init__(self, model_name="abhishtagatya/wav2vec2-base-960h-asv19-deepfake"):
        super().__init__()
        print(f"Loading ASV19 fine-tuned deepfake model: {model_name}")
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        # This model already has a sequence classification head fine-tuned for ASVspoof 2019
        self.wav2vec2 = Wav2Vec2ForSequenceClassification.from_pretrained(model_name)

    def forward(self, input_values):
        outputs = self.wav2vec2(input_values=input_values)
        return outputs.logits

def process_audio(file_path, feature_extractor):
    speech, sr = librosa.load(file_path, sr=16000)
    inputs = feature_extractor(speech, sampling_rate=sr, return_tensors="pt")
    # For fine-tuned models, we return the padded inputs
    return inputs.input_values[0]

if __name__ == "__main__":
    print("Initializing Wav2Vec 2.0 ASV19 Deepfake Detector...")
    model = Wav2Vec2DeepfakeDetector()
    print("Model initialized successfully.")
