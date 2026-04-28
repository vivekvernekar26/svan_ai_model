import os
from supabase import create_client, Client
import urllib.request
import torch
from wav2vec_detector import process_audio

# Setup your Supabase keys from environment or hardcode securely
url: str = os.environ.get("SUPABASE_URL", "YOUR_SUPABASE_URL")
key: str = os.environ.get("SUPABASE_KEY", "YOUR_SUPABASE_ANON_KEY")

def process_vapi_data(detector_model):
    print("--- Integrating Vapi Database from Supabase ---")
    if url == "YOUR_SUPABASE_URL":
        print("Please set your SUPABASE_URL and SUPABASE_KEY to run live queries.")
        print("Simulating Supabase Fetch...")
        data = [
            {"id": "call_123", "transcript": "nanna hesaru vivek, nanu illi kelsa madthini", "recording_url": "dummy"},
            {"id": "call_456", "transcript": "idhu ondu krutaka dhvani anuvadaka.", "recording_url": "dummy"}
        ]
    else:
        # Live connection
        supabase: Client = create_client(url, key)
        # Assuming vapi_calls is the table name where transcriptions and audio are stored
        response = supabase.table("vapi_calls").select("id, transcript, recording_url").limit(10).execute()
        data = response.data
    
    print(f"Fetched {len(data)} transcribed rows from Supabase.")
    
    for row in data:
        record_id = row.get("id")
        transcript = row.get("transcript")
        recording_url = row.get("recording_url")
        
        print(f"\nAnalyzing Call ID: {record_id}")
        print(f"--> Transcript Data: {transcript}")
        
        if recording_url and recording_url != "dummy":
            audio_path = f"tmp_{record_id}.wav"
            try:
                urllib.request.urlretrieve(recording_url, audio_path)
                
                # Check behavior/deepfake anomaly using our trained model
                input_values = process_audio(audio_path, detector_model.feature_extractor)
                # Ensure input has batch dimension
                input_values = input_values.unsqueeze(0)
                
                with torch.no_grad():
                    logits = detector_model(input_values)
                
                # The ASV19 model classes: 0 -> bona-fide (real), 1 -> spoof (fake)
                prediction = torch.argmax(logits, dim=-1).item()
                behavior = "Genuine (Normal Behavior)" if prediction == 0 else "Spoofed Pattern Detected"
                
                print(f"--> Behavior Pattern: {behavior}")
                
            except Exception as e:
                print(f"Error analyzing audio: {e}")
            finally:
                if os.path.exists(audio_path):
                    os.remove(audio_path)
        else:
            print("--> (No Audio URL Provided, simulated check)")

if __name__ == "__main__":
    from wav2vec_detector import Wav2Vec2DeepfakeDetector
    model = Wav2Vec2DeepfakeDetector()
    process_vapi_data(model)
