from resemblyzer import VoiceEncoder, preprocess_wav
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class EndToEndDeepfakeDetector:
    def __init__(self):
        print("Loading Resemblyzer VoiceEncoder...")
        self.encoder = VoiceEncoder()
    
    def extract_embedding(self, file_path):
        """Extract speaker embedding using Resemblyzer."""
        wav = preprocess_wav(Path(file_path))
        embed = self.encoder.embed_utterance(wav)
        return embed

    def verify_voice_consistency(self, original_voice_path, suspected_fake_path, threshold=0.75):
        """
        Verify if the suspected fake voice is likely the same speaker or a deepfake/spoof.
        Returns True if they match well (likely real), False if they are very different (likely spoofed/fake).
        """
        emb1 = self.extract_embedding(original_voice_path)
        emb2 = self.extract_embedding(suspected_fake_path)
        
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        is_consistent = similarity >= threshold
        
        return {
            "similarity_score": float(similarity),
            "is_consistent": bool(is_consistent),
            "threshold_used": threshold,
            "conclusion": "Voice matches the original profile." if is_consistent else "Voice is significantly different. Potential Deepfake/Spoof."
        }

if __name__ == "__main__":
    detector = EndToEndDeepfakeDetector()
    print("Resemblyzer initialization complete. Ready for End-to-End detection via voice embeddings.")
