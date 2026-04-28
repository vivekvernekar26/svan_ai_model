import os
import glob
from wav2vec_detector import Wav2Vec2DeepfakeDetector, process_audio
from resemblyzer_detector import EndToEndDeepfakeDetector

def main():
    print("--- Voice Deepfake & Behavior Detection Pipeline ---")
    data_files = glob.glob("data/*.mp3")
    if not data_files:
        print("No audio files found. Please run 'python generate_synthetic_test.py' first.")
        return

    # 1. Test Resemblyzer End-to-End Detector
    print("\n[1] Testing Resemblyzer End-to-End Deepfake Detector:")
    resemblyzer_det = EndToEndDeepfakeDetector()
    
    # Let's compare real_0 with fake_0
    real_sample = "data/real_0.mp3"
    fake_sample = "data/fake_0.mp3"
    
    if os.path.exists(real_sample) and os.path.exists(fake_sample):
        print(f"Comparing genuine voice ({real_sample}) against suspected sample ({fake_sample})...")
        result = resemblyzer_det.verify_voice_consistency(real_sample, fake_sample)
        print("Resemblyzer Results:")
        print(f"Similarity Score: {result['similarity_score']:.4f}")
        print(f"Conclusion: {result['conclusion']}")
        
    # 2. Test Wav2Vec 2.0 Transformer 
    print("\n[2] Testing Wav2Vec 2.0 Deepfake Transformer (Base Inference Check):")
    wav_det = Wav2Vec2DeepfakeDetector()
    
    print(f"Extracting features from {real_sample} via Wav2Vec2...")
    input_values = process_audio(real_sample, wav_det.feature_extractor)
    
    # We add batch dimension
    input_values = input_values.unsqueeze(0)
    
    logits = wav_det(input_values)
    print(f"Wav2Vec2 Logits output shape: {logits.shape}")
    print(f"Wav2Vec2 Raw Output: {logits.detach().numpy()}")
    
    print("\nPipeline check completed successfully. Both models are operational.")

if __name__ == "__main__":
    main()
