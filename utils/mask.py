import numpy as np

def create_mask(signal, missing_rate=0.3):
    mask = np.random.rand(len(signal)) > missing_rate
    observed = signal * mask
    return observed, mask