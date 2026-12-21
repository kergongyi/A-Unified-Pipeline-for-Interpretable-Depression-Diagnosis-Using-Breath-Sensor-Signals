import numpy as np
import pywt
from scipy.signal import stft
from scipy.stats import entropy
from vmdpy import VMD


def wavelet_channel(x):
    x = np.array(x, dtype=float, copy=True)
    coeffs = pywt.wavedec(x, "db4", level=4)
    energies = np.array([np.sum(c * c) for c in coeffs[1:]])
    feat = np.concatenate([energies, energies / (energies.sum() + 1e-12), coeffs[0]])
    return (feat - feat.mean()) / (feat.std() + 1e-12)


def stft_channel(x):
    f, _, z = stft(x, fs=8, nperseg=64, noverlap=32)
    s = np.abs(z)
    power = s * s
    p = power / (power.sum() + 1e-12)
    center = np.sum(f[:, None] * p) / p.sum()
    width = np.sqrt(np.sum((f[:, None] - center) ** 2 * p))
    return np.array(
        [
            center,
            width,
            entropy(p.ravel()),
            np.mean(np.sqrt(np.sum(np.diff(s, axis=1) ** 2, axis=0))),
            power.mean(),
            f[np.argmax(power.sum(axis=1))],
        ]
    )


def permutation_entropy(x, order=5):
    windows = np.lib.stride_tricks.sliding_window_view(np.asarray(x), order)
    indices = np.argsort(windows, axis=1)
    hashes = (indices * np.power(order, np.arange(order))).sum(axis=1)
    _, counts = np.unique(hashes, return_counts=True)
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p))


def vmd_channel(x):
    u, _, _ = VMD(x, 2000, 0, 4, 0, 1, 1e-07)
    energies = np.sum(u * u, axis=1)
    total = energies.sum()
    feats = []
    for imf, en in zip(u, energies):
        rms = np.sqrt(np.mean(imf * imf))
        feats.extend(
            [
                rms,
                rms / (np.mean(np.abs(imf)) + 1e-10),
                permutation_entropy(imf),
                en / (total + 1e-10),
            ]
        )
    return np.r_[feats, entropy(energies)]


def extract_features(signals, method):
    extractors = {"wavelet": wavelet_channel, "stft": stft_channel, "vmd": vmd_channel}
    if method not in extractors:
        raise ValueError("method must be wavelet, stft or vmd")
    signals = np.asarray(signals, dtype=float)
    result = np.array(
        [
            np.concatenate([extractors[method](channel) for channel in record])
            for record in signals
        ]
    )
    return result
