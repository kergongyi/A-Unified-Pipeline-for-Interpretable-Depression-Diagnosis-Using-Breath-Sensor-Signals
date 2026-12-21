import numpy as np


def response_time(signal, fraction):
    signal = np.asarray(signal, dtype=float)
    if not 0 < fraction < 1:
        raise ValueError("Response fraction must lie strictly between zero and one")
    maximum_index = int(np.argmax(signal))
    threshold = signal[maximum_index] * fraction
    indices = np.flatnonzero(signal[: maximum_index + 1] >= threshold)
    if not len(indices):
        return np.nan
    return float(indices[np.argmin(np.abs(signal[indices] - threshold))] / 8)


def extract_channel(signal):
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or len(signal) < 3 or not np.isfinite(signal).all():
        raise ValueError("Key parameters require a finite one-dimensional response")
    peak = int(np.argmax(signal))
    recovery = signal[peak:]
    curvature = np.nan
    if len(recovery) >= 2:
        first = np.gradient(recovery)
        second = np.gradient(first)
        curvature = float(np.max(np.abs(second) / (1 + first**2) ** 1.5))
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    before = integrate(np.abs(signal[: peak + 1]), dx=1 / 8)
    after = integrate(np.abs(recovery), dx=1 / 8)
    total = integrate(np.abs(signal), dx=1 / 8)
    return np.array(
        [
            response_time(signal, 0.3),
            response_time(signal, 0.6),
            curvature,
            before / after if after > 1e-9 else np.nan,
            signal[peak] / total if total > 1e-12 else np.nan,
        ]
    )


def extract_key_parameters(signals):
    signals = np.asarray(signals, dtype=float)
    return np.asarray(
        [[extract_channel(channel) for channel in record] for record in signals]
    )
