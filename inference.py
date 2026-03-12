import os
import sys
import numpy as np
import librosa
import joblib
import scipy.stats
import warnings

warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
# Matches the 'Bispectrum ONLY' training script
MODEL_PATH = "physics_voice_model.pkl"
SCALER_PATH = "physics_scaler.pkl"

# =============================================================================
#  1. FEATURE EXTRACTION (Exact Match: 11 Features)
# =============================================================================

def extract_bispectral_features(y, sr):
    """
    Extracts Bicoherence features to detect non-linear phase coupling.
    """
    try:
        n_fft = 64
        hop_length = 32
        Y = librosa.stft(y, n_fft=n_fft, hop_length=hop_length, center=False)
        n_freq = Y.shape[0]

        b_num_accum = []
        b_denom_accum = []
        
        for f1 in range(n_freq):
            for f2 in range(n_freq):
                if f1 + f2 >= n_freq: break
                
                # Bispectrum term
                spec_prod = Y[f1] * Y[f2] * np.conjugate(Y[f1+f2])
                # Normalization term
                denom = np.mean(np.abs(Y[f1] * Y[f2])) * np.mean(np.abs(Y[f1+f2]))
                
                b_num_accum.append(np.abs(np.mean(spec_prod)))
                b_denom_accum.append(denom)

        b_num = np.array(b_num_accum)
        b_denom = np.array(b_denom_accum)
        
        with np.errstate(divide='ignore', invalid='ignore'):
            bicoherence = b_num / (b_denom + 1e-9)
        
        return np.mean(bicoherence), np.std(bicoherence)
    except:
        return 0.0, 0.0

def extract_physics_features(file_path):
    """
    Extracts 11 Features (No MFCCs):
    - 5 Forensic (Breath, Pitch, Jitter, Floor, ZCR)
    - 4 Statistical (Rolloff, Flux, Skew, Kurtosis)
    - 2 Bispectral (Bicoherence Mean, Bicoherence Std)
    """
    try:
        y, sr = librosa.load(file_path, sr=16000, duration=4)
        
        # --- A. FORENSIC (5) ---
        rms = librosa.feature.rms(y=y)[0]
        intervals = librosa.effects.split(y, top_db=20)
        s_rms = []
        for s, e in intervals: s_rms.extend(rms[librosa.samples_to_frames(s):librosa.samples_to_frames(e)])
        breath_std = np.std(s_rms) if s_rms else 0.0

        pitches, mags = librosa.piptrack(y=y, sr=sr)
        p_series = [pitches[mags[:,t].argmax(), t] for t in range(pitches.shape[1]) if pitches[mags[:,t].argmax(), t] > 50]
        p_std = np.std(p_series) if len(p_series) > 10 else 0.0
        jitter = np.mean(np.abs(np.diff(p_series))) if len(p_series) > 10 else 0.0

        s_int = librosa.effects.split(y, top_db=30)
        mask = np.ones(len(y), bool)
        for s, e in s_int: mask[s:e] = False
        silent = y[mask]
        floor = np.sqrt(np.mean(silent**2)) if len(silent) > 0 else 0.0
        zcr_silence = np.mean(librosa.feature.zero_crossing_rate(silent)) if len(silent) > 0 else 0.0

        # --- B. STATISTICAL (4) ---
        S = np.abs(librosa.stft(y))
        rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85))
        flux = np.mean(librosa.onset.onset_strength(y=y, sr=sr))
        mean_spec = np.mean(S, axis=1)
        skew = scipy.stats.skew(mean_spec)
        kurt = scipy.stats.kurtosis(mean_spec)

        # --- C. BISPECTRAL (2) ---
        bi_mean, bi_std = extract_bispectral_features(y, sr)
        
        # Combine: 5 + 4 + 2 = 11 Features
        return np.array([
            breath_std, p_std, jitter, floor, zcr_silence, 
            rolloff, flux, skew, kurt,
            bi_mean, bi_std
        ])
        
    except Exception as e:
        print(f"Extraction Error: {e}")
        return None

# =============================================================================
#  2. DETAILED FORENSIC REPORT GENERATOR
# =============================================================================

def analyze_forensic_report(features, is_fake, confidence):
    # Unpack Key Features
    # Indices: 0=Breath, 2=Jitter, 3=Floor, 5=Rolloff, 8=Kurtosis, 9=Bispectrum
    breath_val = features[0]
    jitter_val = features[2]
    floor_val = features[3]
    rolloff_val = features[5]
    kurtosis_val = features[8]
    bispectrum_val = features[9]
    
    print("\n📋 FORENSIC SCORECARD & ANALYSIS")
    print("============================================================")
    
    # --- 1. BIOLOGICAL ANALYSIS ---
    print("1️⃣  BIOLOGICAL PLAUSIBILITY")
    
    # Breath
    print(f"   ► Breath Energy Std:  {breath_val:.4f}")
    if breath_val < 0.02:
        print("      🔴 FAIL: Value too low. Signal is unnaturally flat (No breathing).")
    else:
        print("      🟢 PASS: Natural energy fluctuation detected.")

    # Jitter
    print(f"   ► Pitch Jitter:       {jitter_val:.2f}")
    if jitter_val < 1.0:
        print("      🔴 FAIL: Pitch is mathematically perfect. Human cords tremor.")
    else:
        print("      🟢 PASS: Natural micro-tremors detected.")

    print("-" * 60)

    # --- 2. SIGNAL ARTIFACTS ---
    print("2️⃣  SIGNAL ARTIFACTS")

    # Silence
    print(f"   ► Silence Noise Floor: {floor_val:.6f}")
    if floor_val < 0.0001:
        print("      🔴 FAIL: 'Digital Black' detected. Real mics have room tone.")
    else:
        print("      🟢 PASS: Background room tone detected.")

    # Kurtosis
    print(f"   ► Spectral Kurtosis:   {kurtosis_val:.2f}")
    if kurtosis_val > 5.0:
        print("      🔴 FAIL: Distribution is 'Peaked'. Typical of neural synthesis.")
    else:
        print("      🟢 PASS: Normal Gaussian frequency distribution.")

    print("-" * 60)

    # --- 3. PHASE PHYSICS (BISPECTRUM) ---
    print("3️⃣  PHASE PHYSICS (Non-Linear Coupling)")
    print(f"   ► Phase Coupling:      {bispectrum_val:.4f}")
    if bispectrum_val < 0.2:
        print("      🔴 FAIL: Weak coupling. Phase does not match amplitude (Vocoder artifact).")
    else:
        print("      🟢 PASS: Strong non-linear coupling (Physical vocal tract).")

    print("============================================================")
    
    # Final Summary Logic
    if is_fake:
        print(f"\n🚨 CONCLUSION: Significant physics violations detected.")
        print(f"   Primary Reason: ", end="")
        if floor_val < 0.0001: print("Unnatural Silence.")
        elif bispectrum_val < 0.2: print("Vocoder Phase Artifacts (Bispectrum).")
        elif breath_val < 0.02: print("Robotic Flatness (No Breath).")
        else: print("Statistical Anomalies.")
    else:
        print(f"\n✅ CONCLUSION: The audio exhibits natural biological physics.")

# =============================================================================
#  3. MAIN PREDICTION
# =============================================================================

def predict(file_path, return_dict=False):
    if not os.path.exists(MODEL_PATH):
        print("❌ Error: Model files missing.")
        print(f"   Looking for: {MODEL_PATH} and {SCALER_PATH}")
        if return_dict:
            return {"error": "Model files missing"}
        return

    # Load
    clf = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    
    # Extract
    print(f"\n🔍 Scanning: {os.path.basename(file_path)}...")
    raw = extract_physics_features(file_path)
    
    if raw is None:
        print("❌ Error processing audio.")
        if return_dict:
            return {"error": "Error processing audio"}
        return

    # Predict
    scaled = scaler.transform(raw.reshape(1, -1))
    pred = clf.predict(scaled)[0]
    prob = clf.predict_proba(scaled)[0]
    
    is_fake = (pred == 0)
    conf = prob[0] if is_fake else prob[1]
    
    label = "AI_GENERATED" if is_fake else "HUMAN"
    
    # Generate explanation
    explanation = generate_explanation(raw, is_fake)
    
    # If return_dict is True, return structured output for API
    if return_dict:
        return {
            "classification": label,
            "confidence_score": float(conf),
            "explanation": explanation
        }
    
    # Otherwise, print the original format
    color = "\033[91m" if is_fake else "\033[92m"
    reset = "\033[0m"
    
    print("\n" + "="*40)
    print(f" FINAL VERDICT: {color}{label}{reset}")
    print(f" CONFIDENCE:    {conf*100:.2f}%")
    print("="*40)
    
    # Call the Detailed Report
    analyze_forensic_report(raw, is_fake, conf)

def generate_explanation(features, is_fake, confidence=0.0):
    """Generate a comprehensive explanation for the classification based on forensic analysis"""
    
    # Unpack all features
    breath_val = features[0]      # Breath Energy Std
    p_std = features[1]            # Pitch Std
    jitter_val = features[2]       # Pitch Jitter
    floor_val = features[3]        # Silence Noise Floor
    zcr_silence = features[4]      # Zero Crossing Rate
    rolloff_val = features[5]      # Spectral Rolloff
    flux_val = features[6]         # Spectral Flux
    skew_val = features[7]         # Spectral Skewness
    kurtosis_val = features[8]     # Spectral Kurtosis
    bispectrum_mean = features[9]  # Bispectrum Mean
    bispectrum_std = features[10]  # Bispectrum Std
    
    explanations = []
    
    if is_fake:
        # AI-GENERATED VOICE DETECTED
        primary_indicators = []
        secondary_indicators = []
        
        # 1. BIOLOGICAL ANALYSIS
        if breath_val < 0.02:
            primary_indicators.append(
                f"Breath Energy Analysis: Detected unnaturally flat energy patterns (std: {breath_val:.4f}). "
                "Real human speech exhibits continuous micro-variations in breath energy due to respiratory mechanics. "
                "This signal shows mathematical flatness characteristic of AI synthesis without biological breath modeling."
            )
        
        if jitter_val < 1.0:
            primary_indicators.append(
                f"Pitch Jitter Analysis: Pitch stability is mathematically perfect (jitter: {jitter_val:.2f} Hz). "
                "Human vocal cords naturally tremor at 5-10 Hz due to muscular micro-contractions. "
                "This level of pitch perfection is physically impossible in natural human speech and indicates synthetic generation."
            )
        
        # 2. SIGNAL ARTIFACTS
        if floor_val < 0.0001:
            primary_indicators.append(
                f"Silence Noise Floor: Detected 'digital black' silence (floor: {floor_val:.6f}). "
                "Real recordings always contain ambient room tone, electromagnetic noise, and thermal noise from recording equipment. "
                "Complete silence (below 0.0001) indicates the audio was digitally synthesized in a noise-free environment, not recorded from physical space."
            )
        
        if kurtosis_val > 5.0:
            secondary_indicators.append(
                f"Spectral Kurtosis: Frequency distribution is highly peaked (kurtosis: {kurtosis_val:.2f}). "
                "Natural speech has Gaussian frequency spread. Peaked distributions (>5.0) indicate neural network artifacts "
                "where the model over-concentrates energy in specific frequency bands."
            )
        
        # 3. PHASE PHYSICS
        if bispectrum_mean < 0.2:
            primary_indicators.append(
                f"Phase Coupling Analysis: Weak non-linear phase coupling detected (bicoherence: {bispectrum_mean:.4f}). "
                "Human vocal tract is a non-linear resonator creating strong phase-amplitude coupling (>0.2). "
                "This weak coupling ({bispectrum_mean:.4f}) indicates vocoder-based synthesis where phase is artificially reconstructed "
                "rather than naturally generated by physical vocal tract resonance."
            )
        
        # 4. SPECTRAL ANALYSIS
        if zcr_silence > 0.1:
            secondary_indicators.append(
                f"Zero-Crossing Rate: High activity in silent regions (ZCR: {zcr_silence:.4f}). "
                "This suggests digital artifacts or quantization noise typical of AI-generated audio."
            )
        
        if rolloff_val < 3000:
            secondary_indicators.append(
                f"Spectral Rolloff: Abnormally low high-frequency cutoff at {rolloff_val:.0f} Hz. "
                "This frequency band-limiting is characteristic of neural vocoder output limitations."
            )
        
        # Build comprehensive explanation
        explanation_parts = []
        
        if primary_indicators:
            explanation_parts.append("PRIMARY FORENSIC EVIDENCE: " + " ".join(primary_indicators))
        
        if secondary_indicators:
            explanation_parts.append("SUPPORTING INDICATORS: " + " ".join(secondary_indicators))
        
        # Add confidence statement
        if confidence > 0.85:
            explanation_parts.append(
                f"CONCLUSION: With {confidence*100:.1f}% confidence, multiple independent forensic markers confirm AI synthesis. "
                "The combination of missing biological signatures, digital artifacts, and vocoder phase patterns "
                "provides strong evidence this voice was generated by artificial intelligence, not recorded from a human speaker."
            )
        else:
            explanation_parts.append(
                f"CONCLUSION: Analysis indicates AI generation with {confidence*100:.1f}% confidence. "
                "Several forensic anomalies detected suggest synthetic origin."
            )
        
        return " ".join(explanation_parts)
    
    else:
        # HUMAN VOICE DETECTED
        human_indicators = []
        
        # 1. BIOLOGICAL MARKERS PRESENT
        if breath_val >= 0.02:
            human_indicators.append(
                f"Natural Breath Dynamics: Detected organic breath energy fluctuations (std: {breath_val:.4f}). "
                "This variation pattern matches human respiratory mechanics with natural inhale/exhale cycles."
            )
        
        if jitter_val >= 1.0:
            human_indicators.append(
                f"Vocal Cord Tremor: Natural pitch micro-variations detected (jitter: {jitter_val:.2f} Hz). "
                "This tremor signature is consistent with biological vocal cord oscillation and muscular control."
            )
        
        # 2. AUTHENTIC RECORDING ENVIRONMENT
        if floor_val >= 0.0001:
            human_indicators.append(
                f"Room Tone Present: Ambient noise floor detected (level: {floor_val:.6f}). "
                "The presence of background acoustic environment confirms this was recorded in physical space, not digitally synthesized."
            )
        
        # 3. PHYSICAL ACOUSTICS
        if bispectrum_mean >= 0.2:
            human_indicators.append(
                f"Vocal Tract Physics: Strong non-linear phase coupling measured (bicoherence: {bispectrum_mean:.4f}). "
                "This coupling pattern is characteristic of sound production through a physical vocal tract with natural resonance chambers "
                "and non-linear airflow dynamics that cannot be replicated by current AI systems."
            )
        
        # 4. SPECTRAL AUTHENTICITY
        if 2.0 <= kurtosis_val <= 5.0:
            human_indicators.append(
                f"Natural Frequency Distribution: Spectral kurtosis ({kurtosis_val:.2f}) falls within human speech norms. "
                "This Gaussian-like distribution indicates organic sound production."
            )
        
        # Build comprehensive explanation
        explanation_parts = []
        
        if human_indicators:
            explanation_parts.append("FORENSIC VALIDATION: " + " ".join(human_indicators))
        
        # Add confidence statement
        if confidence > 0.85:
            explanation_parts.append(
                f"CONCLUSION: With {confidence*100:.1f}% confidence, this audio exhibits authentic biological and physical markers. "
                "The presence of natural breath patterns, vocal cord tremor, room acoustics, and proper phase coupling "
                "confirms this voice was produced by a human speaker and recorded in a real environment."
            )
        else:
            explanation_parts.append(
                f"CONCLUSION: Analysis indicates human speech with {confidence*100:.1f}% confidence. "
                "Multiple biological signatures detected support natural voice production."
            )
        
        return " ".join(explanation_parts)

if __name__ == "__main__":
   
    INPUT_FILE = "/Users/bignya/Desktop/hclHack/2.wav"
    
    if os.path.exists(INPUT_FILE):
        predict(INPUT_FILE)
    else:
        print(f"❌ File not found: {INPUT_FILE}")