import numpy as np

def transform(x):
    return np.fft.fft(x)

def inverse(X):
    return np.fft.ifft(X).real