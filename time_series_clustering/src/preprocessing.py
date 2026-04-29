import numpy as np
from scipy import ndimage
import pandas as pd

def impute_missing(X):
    if X.ndim == 2:
        X_imputed = np.array([pd.Series(row).interpolate().fillna(method="bfill").fillna(method="ffill").values for row in X])
    else:
        X_imputed = np.array([[[pd.Series(row).interpolate().fillna(method="bfill").fillna(method="ffill").values 
                                for row in dim] for dim in sample] for sample in X])
    return X_imputed

def z_normalize(X):
    if X.ndim == 2:
        means = np.mean(X, axis=1, keepdims=True)
        stds = np.std(X, axis=1, keepdims=True)
        stds[stds == 0] = 1.0
        return (X - means) / stds
    elif X.ndim == 3:
        means = np.mean(X, axis=2, keepdims=True)
        stds = np.std(X, axis=2, keepdims=True)
        stds[stds == 0] = 1.0
        return (X - means) / stds
    return X

def resample_series(X, target_length):
    if target_length is None:
        return X
    def _resample(series):
        curr_len = len(series)
        if curr_len == target_length:
            return series
        x_old = np.linspace(0, 1, curr_len)
        x_new = np.linspace(0, 1, target_length)
        return np.interp(x_new, x_old, series)
    if X.ndim == 2:
        return np.array([_resample(row) for row in X])
    elif X.ndim == 3:
        return np.array([[[_resample(row) for row in dim] for dim in sample] for sample in X])
    return X

def preprocess_dataset(X, config):
    X = impute_missing(X)
    X = z_normalize(X)
    if config.get("target_length"):
        X = resample_series(X, config["target_length"])
    return X
