import numpy as np
from scipy.signal import spectrogram

def transform(x):
    f, t, Sxx = spectrogram(x)
    return Sxx

def inverse(Sxx, original_length):
    recon = np.mean(Sxx, axis=0)

    # Resize to match original signal length
    return np.interp(
        np.linspace(0, len(recon), num=original_length),
        np.arange(len(recon)),
        recon
    )