import numpy as np

def kl_divergence(p, q, eps=1e-8):
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p /= p.sum()
    q /= q.sum()
    return float(np.sum(p * np.log(p / q)))

def psi(expected, actual, buckets=10, eps=1e-8):
    def scale_range(vals, buckets):
        quantiles = np.linspace(0, 100, buckets + 1)
        bins = np.percentile(vals, quantiles)
        return bins

    bins = scale_range(expected, buckets)
    expected_percents = np.histogram(expected, bins=bins)[0] / len(expected)
    actual_percents = np.histogram(actual, bins=bins)[0] / len(actual)
    psi_val = np.sum((expected_percents - actual_percents) * np.log((expected_percents + eps)/(actual_percents + eps)))
    return float(psi_val)
