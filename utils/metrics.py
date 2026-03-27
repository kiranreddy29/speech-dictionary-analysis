import numpy as np
from pystoi import stoi

def psnr(original, reconstructed):
    # Ensure same length
    min_len = min(len(original), len(reconstructed))
    original = original[:min_len]
    reconstructed = reconstructed[:min_len]

    mse = np.mean((original - reconstructed) ** 2)

    if mse == 0:
        return float('inf')

    return 10 * np.log10(np.max(original)**2 / mse)


def compute_stoi(sr, original, reconstructed):
    # Ensure same length
    min_len = min(len(original), len(reconstructed))
    return stoi(original[:min_len], reconstructed[:min_len], sr, extended=False)


def sparsity(x):
    x = np.array(x).flatten()
    return np.sum(np.abs(x) < 1e-3) / len(x)