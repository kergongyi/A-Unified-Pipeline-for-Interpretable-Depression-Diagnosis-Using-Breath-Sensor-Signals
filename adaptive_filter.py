import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import welch
from scipy.stats import kurtosis


def noise_components(raw):
    raw = np.asarray(raw, dtype=float)
    output = np.empty(raw.shape[:2] + (3,), dtype=float)
    for i in range(raw.shape[0]):
        for channel in range(raw.shape[1]):
            signal = raw[i, channel]
            centered = signal - signal.mean()
            frequencies = np.fft.rfftfreq(len(signal), d=1 / 8)
            power = np.abs(np.fft.rfft(centered)) ** 2
            high = power[frequencies >= 1].sum() / (power.sum() + 1e-12)
            _, psd = welch(centered, fs=8, detrend="constant")
            psd = np.maximum(psd, 0)
            probabilities = psd / (psd.sum() + 1e-12)
            positive = probabilities[probabilities > 0]
            entropy = -np.sum(positive * np.log(positive)) / (np.log(len(psd)) + 1e-12)
            output[i, channel] = [entropy, high, kurtosis(signal, fisher=False)]
    return output


def fit_normalizer(components):
    values = np.asarray(components, dtype=float)
    quantile_positions = (np.arange(len(values)) + 0.5) / len(values)
    statistics = []
    for quantile in [0.5, 0.25, 0.75]:
        statistics.append(
            np.asarray(
                [
                    [
                        np.interp(
                            quantile,
                            quantile_positions,
                            np.sort(values[:, channel, component], kind="mergesort"),
                        )
                        for component in range(3)
                    ]
                    for channel in range(values.shape[1])
                ]
            )
        )
    median, lower, upper = statistics
    scale = upper - lower
    scale[np.abs(scale) < 1e-12] = 1
    robust = (values - median) / scale
    minimum = robust.min(axis=0)
    span = robust.max(axis=0) - minimum
    span[np.abs(span) < 1e-12] = 1
    return dict(median=median, scale=scale, minimum=minimum, span=span)


def transformed_kernels(components, normalizer):
    scaled = (
        ((components - normalizer["median"]) / normalizer["scale"])
        - normalizer["minimum"]
    ) / normalizer["span"]
    level = np.clip(
        0.6 * scaled[:, :, 0] + 0.3 * scaled[:, :, 1] + 0.1 * scaled[:, :, 2], 0, 1
    )
    kernels = np.rint(3 + np.sqrt(level) * 24).astype(int)
    kernels[kernels < 3] = 3
    kernels += (kernels % 2 == 0).astype(int)
    return kernels


def filter_signals(raw, kernels):
    raw = np.asarray(raw, dtype=float)
    result = np.empty_like(raw)
    for i in range(len(raw)):
        for channel in range(raw.shape[1]):
            kernel = int(kernels[i, channel])
            result[i, channel] = median_filter(
                raw[i, channel], size=kernel, mode="reflect"
            )
    return result


def adaptive_filter(signals, normalizer=None):
    signals = np.asarray(signals, dtype=float)
    components = noise_components(signals)
    if normalizer is None:
        normalizer = fit_normalizer(components)
    kernels = transformed_kernels(components, normalizer)
    return filter_signals(signals, kernels), kernels, normalizer
