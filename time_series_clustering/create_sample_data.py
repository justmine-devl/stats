import numpy as np
import pandas as pd
import os

def create_sample_tsv(path):
    n_samples = 60
    length = 100
    t = np.linspace(0, 1, length)
    data = []
    for i in range(20):
        y = np.sin(2 * np.pi * 1 * t) + np.random.normal(0, 0.1, length)
        data.append([0] + y.tolist())
    for i in range(20):
        y = np.sin(2 * np.pi * 5 * t) + np.random.normal(0, 0.1, length)
        data.append([1] + y.tolist())
    for i in range(20):
        y = np.random.normal(0, 0.1, length)
        data.append([2] + y.tolist())
    df = pd.DataFrame(data)
    df.to_csv(path, sep="\t", index=False, header=False)

def create_sample_ts(path):
    n_samples = 60
    length = 100
    t = np.linspace(0, 1, length)
    with open(path, "w") as f:
        f.write("# Multivariate sample data\n")
        for i in range(n_samples):
            if i < 20:
                d0 = np.sin(2 * np.pi * 1 * t) + np.random.normal(0, 0.1, length)
                d1 = np.cos(2 * np.pi * 1 * t) + np.random.normal(0, 0.1, length)
            elif i < 40:
                d0 = np.sin(2 * np.pi * 5 * t) + np.random.normal(0, 0.1, length)
                d1 = np.sin(2 * np.pi * 5 * t) + np.random.normal(0, 0.1, length)
            else:
                d0 = np.random.normal(0, 0.1, length)
                d1 = np.random.normal(0, 0.1, length)
            combined = np.concatenate([d0, d1])
            f.write(" ".join(map(str, combined)) + "\n")

if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    create_sample_tsv("data/raw/sample.tsv")
    create_sample_ts("data/raw/sample.ts")
