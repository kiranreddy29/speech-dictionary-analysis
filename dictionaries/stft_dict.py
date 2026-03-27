from scipy.signal import stft, istft

def transform(x):
    f, t, Z = stft(x)
    return Z

def inverse(Z):
    _, x = istft(Z)
    return x