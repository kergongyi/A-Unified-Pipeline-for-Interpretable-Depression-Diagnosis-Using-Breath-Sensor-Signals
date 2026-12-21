import numpy as np
from adaptive_filter import adaptive_filter
from feature_extraction import extract_features
from key_parameters import extract_key_parameters
from typical_response_patterns import select_typical_samples


def process_responses(hc, mdd):
    signals = np.concatenate([hc, mdd], axis=0)
    filtered, kernels, normalizer = adaptive_filter(signals)
    features = {
        method: extract_features(filtered, method)
        for method in ["wavelet", "stft", "vmd"]
    }
    typical_samples = {
        "HC": select_typical_samples(filtered[: len(hc)], count=1),
        "MDD": select_typical_samples(filtered[len(hc) :], count=3),
    }
    return {
        "filtered": filtered,
        "kernels": kernels,
        "normalizer": normalizer,
        "features": features,
        "key_parameters": extract_key_parameters(filtered),
        "labels": np.r_[np.zeros(len(hc), dtype=int), np.ones(len(mdd), dtype=int)],
        "typical_samples": typical_samples,
    }
