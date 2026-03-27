import librosa
import numpy as np

def split_voiced_unvoiced(signal, sr):
    zcr = librosa.feature.zero_crossing_rate(signal)[0]

    # Threshold
    threshold = 0.1

    voiced = []
    unvoiced = []

    frame_length = int(len(signal) / len(zcr))

    for i, val in enumerate(zcr):
        start = i * frame_length
        end = start + frame_length

        if val < threshold:
            voiced.extend(signal[start:end])
        else:
            unvoiced.extend(signal[start:end])

    return np.array(voiced), np.array(unvoiced)