# Breath-response processing

Core signal-processing code for noise-adaptive median filtering, wavelet/STFT/VMD feature extraction, key parameters (C1–C5), and typical response patterns.

## Input

Functions accept NumPy arrays directly. Inputs are assumed to be valid, finite, baseline-corrected sensor responses, with the five study channels. `hc` and `mdd` have shape `(samples, 5, time_points)`, sampled at 8 Hz. The channel order is TGS826, FIS SP3S-AQ2, TGS2610D, TGS822 and TGS2603. The study matrices have shapes `(126, 5, 1153)` and `(178, 5, 1153)`. The combined example assumes at least one HC and three MDD samples.

Install the dependencies in `requirements.txt`. The numerical checks used Python 3.8.18.

```sh
python -m pip install -r requirements.txt
```

## Process two existing matrices

With `hc` and `mdd` already defined:

```python
from process_responses import process_responses

result = process_responses(hc, mdd)
filtered = result["filtered"]
wavelet = result["features"]["wavelet"]
stft = result["features"]["stft"]
vmd = result["features"]["vmd"]
key_parameters = result["key_parameters"]
typical_hc = result["typical_samples"]["HC"]["waveforms"]
typical_mdd = result["typical_samples"]["MDD"]["waveforms"]
```

For `N` total samples and 1,153 time points:

| Output                                | Shape or content                                                                 |
| ------------------------------------- | -------------------------------------------------------------------------------- |
| `filtered`                            | `(N, 5, 1153)` filtered responses                                                |
| `kernels`                             | `(N, 5)` odd median-filter lengths                                               |
| `normalizer`                          | Fitted median, scale, minimum and span arrays                                    |
| `features["wavelet"]`                 | `(N, 430)`                                                                       |
| `features["stft"]`                    | `(N, 30)`                                                                        |
| `features["vmd"]`                     | `(N, 85)`                                                                        |
| `key_parameters`                      | `(N, 5, 5)`; axes are sample, sensor, parameter; last axis is C1, C2, C3, C4, C5 |
| `labels`                              | `(N,)`; HC=0, MDD=1                                                              |
| `typical_samples["HC"]["waveforms"]`  | `(1, 5, 1153)`                                                                   |
| `typical_samples["MDD"]["waveforms"]` | `(3, 5, 1153)`                                                                   |

Each typical-sample result also contains `indices`, `scores`, `centers` and `inlier_mask`. `indices` gives zero-based positions within the corresponding original HC or MDD matrix. `scores` contains one score per sample in that group, in original input order; the selected scores are `scores[indices]`. `centers` has shape `(5, time_points)` and contains the DBA reference waveforms. `inlier_mask` has shape `(group_samples, 5)` and records which responses were retained for each sensor's center estimation.

## Use individual modules

```python
from adaptive_filter import adaptive_filter
from feature_extraction import extract_features
from key_parameters import extract_key_parameters
from typical_response_patterns import select_typical_samples

filtered, kernels, normalizer = adaptive_filter(signals)
features = extract_features(filtered, "wavelet")
key_parameters = extract_key_parameters(filtered)
typical_samples = select_typical_samples(filtered, count=3)
```

`signals` has shape `(N, 5, T)`. For typical-sample selection, pass responses from one group. The combined entry fits the adaptive-filter normalization to the pooled HC/MDD array without reading diagnosis labels; group membership is used only for typical-sample selection and the returned labels.

For downstream predictive evaluation, fit filter normalization on training recordings and reuse it for evaluation recordings:

```python
train_filtered, _, fitted = adaptive_filter(train_signals)
test_filtered, _, _ = adaptive_filter(test_signals, normalizer=fitted)
train_features = extract_features(train_filtered, "wavelet")
test_features = extract_features(test_filtered, "wavelet")
```

## Calculation conventions

* Noise-adaptive median filtering uses sensor-specific normalization of spectral entropy, ≥1 Hz power ratio and Pearson kurtosis, with weights 0.6/0.3/0.1. The weighted score is clipped to [0, 1], mapped to `3 + 24 * sqrt(score)`, rounded with NumPy's nearest-integer rule, and increased by one if even. Kernel lengths are 3–27 and boundary handling is reflection.

* Wavelet features use db4 at level 4: D4–D1 energies, their energy ratios, then A4 coefficients. Each sensor's feature vector is standardized across its own components. STFT uses 64-point segments and 32-point overlap, returning spectral centroid, spectral bandwidth, spectral entropy, spectral flux, mean power and dominant frequency. VMD returns RMS, shape factor, permutation entropy and energy ratio for each of four modes, followed by energy-distribution entropy. It uses alpha=2000 and tolerance=1e-7; permutation entropy uses order 5, delay 1 and base-2 logarithms, while energy-distribution entropy uses natural logarithms. The VMD dependency drops the final observation of an odd-length input. Feature columns are concatenated in sensor order.

* C1/C2 select the observation closest to, but not below, 30%/60% of the maximum, from the start through the peak, and convert its zero-based index to seconds. C3 is the maximum post-peak discrete curvature, calculated from successive gradients with respect to sample index. C4 is the ratio of pre-peak to post-peak absolute areas, with the peak included as a segment endpoint on each side. C5 is peak amplitude divided by total absolute area. Trapezoidal integration uses a 1/8-second interval. Undefined recovery or denominator cases return NaN.

* Typical-sample selection first computes each response's mean DTW distance to the other responses in its group. A response is excluded from center estimation only when this mean distance exceeds the group mean by more than two population standard deviations; equality is retained. The first retained response initializes the center, and one DBA update is applied. The three scoring metrics are DTW distance (the square root of the optimal accumulated squared error), relative absolute energy difference, and normalized Euclidean residual. Each metric is standardized across all candidate samples in that group before weighting by 0.8/0.1/0.1. Scores are averaged across sensors. All responses remain candidates for scoring against the screened center.
