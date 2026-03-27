from scipy.fftpack import dct, idct

def transform(x):
    return dct(x, norm='ortho')

def inverse(X):
    return idct(X, norm='ortho')