import pandas as pd
import numpy as np
from scipy import stats

def summarize_results(results_df):
    summary = results_df.groupby("method").agg(["mean", "std", "median"])
    return summary

def run_statistical_tests(results_df):
    methods = results_df["method"].unique()
    metrics = [col for col in results_df.columns if col not in ["method", "seed"]]
    test_results = []
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            m1 = methods[i]
            m2 = methods[j]
            for metric in metrics:
                vals1 = results_df[(results_df["method"] == m1)].sort_values("seed")[metric].values
                vals2 = results_df[(results_df["method"] == m2)].sort_values("seed")[metric].values
                if len(vals1) > 0 and len(vals2) > 0:
                    stat, p_val = stats.wilcoxon(vals1, vals2)
                    test_results.append({"method1": m1, "method2": m2, "metric": metric, "statistic": stat, "p_value": p_val})
    return pd.DataFrame(test_results)
