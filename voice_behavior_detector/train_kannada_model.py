import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from wav2vec_detector import Wav2Vec2DeepfakeDetector, process_audio

class KannadaAudioDataset(Dataset):
    def __init__(self, file_paths, labels, feature_extractor):
        self.file_paths = file_paths
        self.labels = labels
        self.feature_extractor = feature_extractor
        
    def __len__(self):
        return len(self.file_paths)
        
    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label = self.labels[idx]
        input_values = process_audio(file_path, self.feature_extractor)
        return input_values, torch.tensor(label, dtype=torch.long)

def collate_fn(batch):
    inputs, labels = zip(*batch)
    # We pad the 1D waveforms so they have the same size.
    max_len = max([inp.size(0) for inp in inputs])
    padded_inputs = torch.zeros(len(inputs), max_len)
    for i, inp in enumerate(inputs):
        padded_inputs[i, :inp.size(0)] = inp
    return padded_inputs, torch.stack(labels)

def train_kannada():
    print("--- Fine-tuning Wav2Vec Model on Regional Kannada Language ---")
    detector = Wav2Vec2DeepfakeDetector()
    
    # We only train the classification layers for our specific behavior pattern
    detector.wav2vec2.classifier.train()
    
    # Unfreeze the base feature encoder to allow the network to learn robust TTS representations
    detector.wav2vec2.wav2vec2.requires_grad_(True)
    
    real_files = glob.glob("data_kn/real_*.mp3")
    fake_files = glob.glob("data_kn/fake_*.wav")
    all_files = real_files + fake_files
    
    # Bona-fide (real) -> 0, Spoof (fake) -> 1
    labels = [0] * len(real_files) + [1] * len(fake_files)
    
    if len(all_files) == 0:
        print("No Kannada audio data found. Please run generate_kannada_data.py first.")
        return
        
    print(f"Loaded {len(real_files)} Real and {len(fake_files)} Synthetic Kannada behaviors.")
    
    dataset = KannadaAudioDataset(all_files, labels, detector.feature_extractor)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)
    
    optimizer = optim.Adam(detector.parameters(), lr=3e-5)
    criterion = nn.CrossEntropyLoss()
    
    epochs = 5
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_inputs, batch_labels in dataloader:
            optimizer.zero_grad()
            
            # The model outputs a dictionary like response, get logits
            logits = detector(batch_inputs)
            loss = criterion(logits, batch_labels)
            
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(dataloader):.4f}")
        
    print("Training complete! The sequence classifier head is now fine-tuned.")
    torch.save(detector.wav2vec2.state_dict(), "kannada_finetuned_asv19.pt")
    print("Saved fine-tuned Kannada ASV19 behavior model to kannada_finetuned_asv19.pt")

if __name__ == "__main__":
    train_kannada()
