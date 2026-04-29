import numpy as np
from scipy.fft import fft

def extract_statistical_features(X):
    if X.ndim == 2:
        means = np.mean(X, axis=1)
        stds = np.std(X, axis=1)
        mins = np.min(X, axis=1)
        maxs = np.max(X, axis=1)
        return np.stack([means, stds, mins, maxs], axis=1)
    elif X.ndim == 3:
        all_features = []
        for sample in X:
            sample_features = []
            for dim in sample:
                sample_features.extend([np.mean(dim), np.std(dim), np.min(dim), np.max(dim)])
            all_features.append(sample_features)
        return np.array(all_features)
    return np.array([])

def extract_frequency_features(X):
    if X.ndim == 2:
        fft_vals = np.abs(fft(X, axis=1))
        return fft_vals[:, :5] 
    elif X.ndim == 3:
        all_features = []
        for sample in X:
            sample_features = []
            for dim in sample:
                fft_vals = np.abs(fft(dim))
                sample_features.extend(fft_vals[:5])
            all_features.append(sample_features)
        return np.array(all_features)
    return np.array([])

def build_feature_matrix(X):
    stat_feat = extract_statistical_features(X)
    freq_feat = extract_frequency_features(X)
    return np.hstack([stat_feat, freq_feat])
