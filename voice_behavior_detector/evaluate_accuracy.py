import glob
import torch
from torch.utils.data import DataLoader
from wav2vec_detector import Wav2Vec2DeepfakeDetector
from train_kannada_model import KannadaAudioDataset, collate_fn
import warnings
warnings.filterwarnings("ignore")

def evaluate():
    print("--- Evaluating Fine-Tuned Kannada Model Accuracy ---")
    detector = Wav2Vec2DeepfakeDetector()
    
    # Load the fine-tuned weights
    try:
        # Load weights on cpu explicitly if needed, but defaults to current device usually
        detector.wav2vec2.load_state_dict(torch.load("kannada_finetuned_asv19.pt", map_location=torch.device('cpu')))
        print("Loaded fine-tuned model weights successfully.")
    except Exception as e:
        print(f"Warning: Could not load fine-tuned weights ({e}). Evaluating default base model instead.")
        
    detector.eval()
    
    real_files = glob.glob("data_kn/real_*.mp3")
    fake_files = glob.glob("data_kn/fake_*.wav")
    all_files = real_files + fake_files
    labels = [0] * len(real_files) + [1] * len(fake_files)
    
    if len(all_files) == 0:
        print("No Kannada audio data found to evaluate on.")
        return
        
    dataset = KannadaAudioDataset(all_files, labels, detector.feature_extractor)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate_fn)
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_inputs, batch_labels in dataloader:
            logits = detector(batch_inputs)
            predictions = torch.argmax(logits, dim=-1)
            
            correct += (predictions == batch_labels).sum().item()
            total += batch_labels.size(0)
            
    accuracy = (correct / total) * 100
    print(f"\nFinal Accuracy on Kannada Set: {correct}/{total} predictions correct -> {accuracy:.2f}% Accuracy")

if __name__ == "__main__":
    evaluate()
