import pandas as pd
import numpy as np
import os

def load_tsv(path):
    df = pd.read_csv(path, sep="\t", header=None)
    first_col = df.iloc[:, 0]
    if first_col.nunique() < len(df) * 0.5 and np.issubdtype(first_col.dtype, np.integer):
        y = first_col.values
        X = df.iloc[:, 1:].values
    else:
        y = None
        X = df.values
    return X, y

def load_ts(path):
    with open(path, "r") as f:
        lines = f.readlines()
    data_lines = [l for l in lines if l.strip() and not l.startswith("#")]
    samples = []
    for line in data_lines:
        vals = np.fromstring(line, sep=" ")
        samples.append(vals)
    X = np.array(samples)
    return X, None

def load_dataset(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".tsv":
        return load_tsv(path)
    elif ext == ".ts":
        return load_ts(path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
