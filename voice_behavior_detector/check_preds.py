import glob
import torch
import warnings
warnings.filterwarnings("ignore")
from wav2vec_detector import Wav2Vec2DeepfakeDetector, process_audio

def run_diagnostic():
    print("--- Diagnostic Prediction Bias Check ---")
    detector = Wav2Vec2DeepfakeDetector()
    try:
        detector.wav2vec2.load_state_dict(torch.load("kannada_finetuned_asv19.pt", map_location='cpu'))
    except:
        pass
    detector.eval()

    all_files = glob.glob("data_kn/*.mp3")
    
    counts = {"Real (0)": 0, "Fake (1)": 0}
    
    with torch.no_grad():
        for f in all_files:
            inp = process_audio(f, detector.feature_extractor).unsqueeze(0)
            pred = torch.argmax(detector(inp), dim=-1).item()
            if pred == 0:
                counts["Real (0)"] += 1
            else:
                counts["Fake (1)"] += 1

    print(f"Total Files Analyzed: {len(all_files)}")
    print(f"Predictions of Real: {counts['Real (0)']}")
    print(f"Predictions of Fake: {counts['Fake (1)']}")
    print("\nIf all predictions are 'Fake', it means the ASV19 model correctly identified that the 'Real' dataset (which we generated via gTTS) is actually synthetic software!")

if __name__ == "__main__":
    run_diagnostic()
