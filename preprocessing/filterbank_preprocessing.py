import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

INPUT_DIR = "preprocessed_cw_traces/gtsrb_test_adv"
OUTPUT_DIR = "filterbanks_cw/test_adv"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR + "/images", exist_ok=True)

fs = 1_000_000_000  # 1 GHz sampling rate
n_fft = 4096        # Frequency resolution
hop_length = 256 

NORMALIZE_PER_SAMPLE = True    # Z-score normalization
REMOVE_DC = True               # Remove DC offset

SAVE_IMAGES = True
MAX_IMAGES = 10

MAX_FILES = 50000

def create_optimized_filterbank(n_freqs, freqs):
    """
    Create the filterbank
    """
    centers_peak  = np.linspace(230e6, 270e6, 150)
    centers = np.concatenate([centers_peak])
    
    stft_bin_width = fs / n_fft 
    sigma = 2.0 * stft_bin_width  # 2× STFT resolution for smooth overlap
    sigma_frac = sigma / (fs / 2)
    
    print(f"  Gaussian σ: {sigma/1e3:.1f} kHz (sigma_frac={sigma_frac:.6f})")
    
    fb = np.zeros((len(centers), n_freqs), dtype=np.float32)
    for i, c in enumerate(centers):
        fb[i] = np.exp(-0.5 * ((freqs - c) / sigma)**2)
    
    # Normalize each filter
    fb /= fb.max(axis=1, keepdims=True) + 1e-12
    
    return torch.from_numpy(fb), centers


def preprocess_trace(trace, fb, fs, n_fft, hop_length, 
                    remove_dc=True, normalize=True):
    """
    Preprocess EM trace into spectrogram.
    
    Args:
        trace: Raw EM trace [n_samples]
        fb: Filterbank [n_filters, n_freqs]
        fs: Sampling frequency
        n_fft: FFT size
        hop_length: STFT hop length
        remove_dc: Remove DC component
        normalize: Per-sample z-score normalization
    
    Returns:
        spec: Processed spectrogram [n_features, n_frames]
              n_features = n_filters
    """
    if isinstance(trace, np.ndarray):
        trace = torch.tensor(trace, dtype=torch.float32)
    else:
        trace = trace.float()
        
    if remove_dc:
        trace = trace - trace.mean()
    
    # Compute STFT
    stft = torch.stft(trace,n_fft=n_fft, hop_length=hop_length, 
                      window=torch.hann_window(n_fft), return_complex=True, center=True) 
    
    # Power spectrum
    spec = torch.abs(stft).pow(2)
    
    # Apply filterbank
    spec_fb = torch.matmul(fb, spec)  # [n_filters, n_frames]
    
    # Convert to dB scale
    spec_db = 10 * torch.log10(spec_fb + 1e-12)
    
    # Per-sample normalization
    if normalize:
        spec_db = (spec_db - spec_db.mean()) / (spec_db.std() + 1e-12)
    
    return spec_db

if __name__ == "__main__":
    print("="*70)
    print("CREATING OPTIMIZED FILTERBANK")
    print("="*70)

    # Compute frequency axis from dummy STFT
    dummy_trace = torch.zeros(124000)
    stft = torch.stft(
        dummy_trace,
        n_fft=n_fft,
        hop_length=hop_length,
        window=torch.hann_window(n_fft),
        return_complex=True,
        center=True
    )
    n_freqs = stft.size(0)
    freqs = np.linspace(0, fs/2, n_freqs)

    # Create optimized filterbank
    fb, centers = create_optimized_filterbank(n_freqs, freqs)

    img_count = 0
    file_list = sorted([f for f in os.listdir(INPUT_DIR) if f.endswith(".pt")])
    total_files = len(file_list)
    file_count = 0
    for idx, fname in enumerate(file_list, 1):
        if file_count >= MAX_FILES:
            break
        file_count += 1

        fpath = os.path.join(INPUT_DIR, fname)
        trace = torch.load(fpath).squeeze()
        
        # Preprocess with all enhancements
        spec_db = preprocess_trace(
            trace, fb, fs, n_fft, hop_length,
            remove_dc=REMOVE_DC,
            normalize=NORMALIZE_PER_SAMPLE,
            add_deltas=ADD_DELTA_FEATURES
        )
        
        # Save as .pt
        out_pt = os.path.join(OUTPUT_DIR, fname.replace(".pt", "_spec.pt"))
        torch.save(spec_db, out_pt)
        
        if idx % 500 == 0 or idx == total_files:
            print(f"Processed {idx}/{total_files} files ({100*idx/total_files:.1f}%)")


    print("\n" + "="*70)
    print("PREPROCESSING COMPLETE")
    print("="*70)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Total files processed: {total_files}")
    print("="*70)
