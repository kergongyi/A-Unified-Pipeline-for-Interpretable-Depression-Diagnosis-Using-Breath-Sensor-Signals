import numpy as np
from dtaidistance import dtw
from dtaidistance.dtw_barycenter import dba


def inlier_mask(channel_data, threshold=2.0):
    data = np.ascontiguousarray(channel_data, dtype=np.double)
    if data.ndim != 2 or not len(data) or not np.isfinite(data).all():
        raise ValueError("Expected a nonempty matrix of finite responses")
    if len(data) < 3:
        return np.ones(len(data), dtype=bool)
    distances = np.zeros((len(data), len(data)))
    for i in range(len(data)):
        for j in range(i + 1, len(data)):
            distances[i, j] = distances[j, i] = dtw.distance_fast(data[i], data[j])
    means = distances.sum(axis=1) / (len(data) - 1)
    deviation = means.std()
    if deviation < 1e-12:
        return np.ones(len(data), dtype=bool)
    return means <= means.mean() + threshold * deviation


def select_typical_samples(signals, count=1):
    signals = np.ascontiguousarray(signals, dtype=np.double)
    if (
        signals.ndim != 3
        or not np.isfinite(signals).all()
        or not isinstance(count, (int, np.integer))
        or not 1 <= count <= len(signals)
    ):
        raise ValueError("Invalid response array or typical-sample count")
    scores, masks, centers = [], [], []
    for channel in range(signals.shape[1]):
        data = np.ascontiguousarray(signals[:, channel])
        retained = inlier_mask(data)
        if not retained.any():
            raise ValueError("No responses retained for the barycenter")
        center = data[retained][0].copy()
        center = dba(data[retained], c=center)
        energy = np.sum(center**2)
        norm = np.linalg.norm(center)
        if energy <= 1e-12 or norm <= 1e-12:
            raise ValueError("Center has negligible energy")
        distances = np.array(
            [dtw.distance_fast(record, np.ascontiguousarray(center)) for record in data]
        )
        metrics = np.vstack(
            [
                distances,
                np.abs(np.sum(data**2, axis=1) - energy) / energy,
                np.linalg.norm(data - center, axis=1) / norm,
            ]
        )
        scale = metrics.std(axis=1, keepdims=True)
        scale[scale < 1e-12] = 1
        standardized = (metrics - metrics.mean(axis=1, keepdims=True)) / scale
        scores.append(np.array([0.8, 0.1, 0.1]) @ standardized)
        masks.append(retained)
        centers.append(center)
    scores = np.mean(scores, axis=0)
    selected = np.argsort(scores, kind="stable")[:count]
    return {
        "indices": selected,
        "scores": scores,
        "centers": np.asarray(centers),
        "inlier_mask": np.asarray(masks).T,
        "waveforms": signals[selected],
    }
