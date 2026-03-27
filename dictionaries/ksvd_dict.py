from sklearn.decomposition import DictionaryLearning
import numpy as np

def learn_dictionary(signal):
    patches = signal.reshape(-1, 1)
    model = DictionaryLearning(n_components=100)
    X = model.fit_transform(patches)
    return model, X

def reconstruct(model, X):
    return np.dot(X, model.components_)