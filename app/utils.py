# normalization + similarity
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from math import sqrt

FEATURE_KEYS = ["tempo", "spectral_centroid", "rms", "duration", "zcr", "rolloff"]

def row_to_vector(row):
    """Given a DB row or dict, return numpy array of feature vector in FEATURE_KEYS order"""
    return np.array([getattr(row, k) if hasattr(row, k) else row.get(k) for k in FEATURE_KEYS], dtype=float)

def normalize_matrix(X):
    """
    Simple feature normalization (z-score). X: (n_samples, n_features)
    returns (X_norm, means, stds)
    """
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)
    stds[stds == 0] = 1.0
    Xn = (X - means) / stds
    return Xn, means, stds

def cosine_sim(vec, matrix):
    """
    vec: 1d array (n_features,)
    matrix: 2d array (n_samples, n_features)
    returns 1d array of similarity scores between 0-1 (not strictly bounded if not normalized)
    Use sklearn's cosine_similarity for convenience.
    """
    vec = vec.reshape(1, -1)
    sims = cosine_similarity(vec, matrix)[0]
    return sims

def euclidean_dist(vec, matrix):
    """
    returns euclidean distances for each row in matrix
    """
    diffs = matrix - vec.reshape(1, -1)
    dists = np.sqrt((diffs ** 2).sum(axis=1))
    return dists
