import librosa
import numpy as np

def analyze_voice_stress(audio_path):
    print(f"Analyzing {audio_path} for Deception Patterns...\n")
    y, sr = librosa.load(audio_path, sr=None)
    
    # 1. Pitch Instability (Micro-tremors are a classic sign of lying/stress)
    f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
    f0_voiced = f0[voiced_flag]
    
    if len(f0_voiced) < 5:
        print("Error: Audio too short or unvoiced.")
        return
        
    pitch_variance = np.var(f0_voiced)
    pitch_mean = np.mean(f0_voiced)
    pitch_instability = pitch_variance / pitch_mean if pitch_mean > 0 else 0
    
    # 2. Speaking Rate & Cognitive Pauses (Liars take longer to formulate answers)
    intervals = librosa.effects.split(y, top_db=20)
    total_duration = len(y) / sr
    voiced_duration = sum([(end - start) / sr for start, end in intervals])
    silence_ratio = 1.0 - (voiced_duration / total_duration)
    
    # 3. Energy / Amplitude Variance (Volatile emotional states)
    rmse = librosa.feature.rms(y=y)[0]
    energy_variance = np.var(rmse)

    print("--- 🎙️ Voice Stress Analysis (VSA) Metrics ---")
    print(f"- Pitch Instability (Tremor Base): {pitch_instability:.2f} (High implies stress/deception)")
    print(f"- Silence/Pause Ratio: {silence_ratio:.2f} (High implies cognitive load/hesitation)")
    print(f"- Energy Volatility: {energy_variance:.4f} (High implies emotional volatility)\n")
    
    # VSA Heuristic Algorithm
    deception_score = 0
    if pitch_instability > 2.0: deception_score += 40
    if silence_ratio > 0.2: deception_score += 30
    if energy_variance > 0.005: deception_score += 30
    
    print("--- ⚖️ Deception / Truth Assessment ---")
    print(f"Algorithm Deception Risk Score: {deception_score}/100")
    if deception_score < 40:
        print("\033[92mVerdict: TRUTH (Low stress, relaxed vocal chords, stable pitch)\033[0m")
    elif deception_score < 70:
        print("\033[93mVerdict: INCONCLUSIVE / MILD STRESS (Possible exaggeration or anxiety)\033[0m")
    else:
        print("\033[91mVerdict: LIKELY DECEPTION (High cognitive load and vocal micro-stress detected)\033[0m")
        
if __name__ == "__main__":
    # We test it against the synthetic transcript we just generated!
    analyze_voice_stress("emotional_test.mp3")
