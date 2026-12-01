"""Estimate heartbeat-specific BCG timing and compare OBS reconstructions."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import correlate, resample_poly, welch

try:
    from .obs_ga import _fixed_window_bounds
except ImportError:  # Direct imports from the functions directory.
    from obs_ga import _fixed_window_bounds


def align_bcg_events(
    data: np.ndarray, events: np.ndarray, fs: float, start_offset: int, stop_offset: int,
    window_size: int, *, max_lag_sec: float = 0.06, min_correlation: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Return OBS window origins and the BCG peak for each confident fit.

    A local leave-one-out median template estimates the relative shift. The
    origins stay on the original timeline, with zero shift for uncertain fits.
    """
    aligned = events.copy()
    peaks = np.full(events.shape, -1, dtype=int)
    lag_limit = round(max_lag_sec * fs)
    left = max(round(0.08 * fs), start_offset + lag_limit)
    right = min(round(0.44 * fs), stop_offset - lag_limit)
    if lag_limit < 2 or right - left < 3 or events.size < 4:
        return aligned, peaks

    offsets = np.arange(left, right)
    lags = np.arange(-lag_limit, lag_limit + 1)
    search_offsets = lags[:, None] + offsets
    windows = data[:, events[:, None] + offsets]
    windows -= windows.mean(axis=-1, keepdims=True)
    for i, event in enumerate(events):
        begin, end = _fixed_window_bounds(events.size, i, window_size)
        neighbors = np.arange(begin, end)
        neighbors = neighbors[neighbors != i]
        if neighbors.size < 3:
            continue
        template = np.median(windows[:, neighbors], axis=1)
        norms = np.linalg.norm(template, axis=-1)
        scale = np.maximum(norms, max(float(np.median(norms)), np.finfo(float).eps))
        template /= scale[:, None]
        candidates = data[:, event + search_offsets]
        candidates -= candidates.mean(axis=-1, keepdims=True)
        candidates /= scale[:, None, None]
        norm = np.linalg.norm(template) * np.sqrt(np.einsum("cls,cls->l", candidates, candidates))
        scores = np.divide(
            np.einsum("cs,cls->l", template, candidates), norm,
            out=np.zeros_like(norm), where=norm > 0,
        )
        # A peak at the search limit has an unresolved shift.
        best = int(np.argmax(scores))
        if best in (0, len(lags) - 1) or scores[best] < min_correlation:
            continue
        lag = lags[best] if scores[best] - scores[lag_limit] >= 0.03 else 0
        shifted = event + lag
        if shifted + start_offset < 0 or shifted + stop_offset > data.shape[1]:
            continue
        # Keep the trigger assignment stable in the presence of closely spaced detections.
        if (i and 2 * shifted <= events[i - 1] + event) or (
            i + 1 < events.size and 2 * shifted >= event + events[i + 1]
        ):
            continue
        aligned[i] = shifted
        peaks[i] = shifted + offsets[np.argmax(np.sum(template**2, axis=0))]
    return aligned, peaks


def bcg_comparison_metrics(
    data: np.ndarray, ecg: np.ndarray, fs: float, ecg_fs: float,
    events: np.ndarray, posterior: list[int],
) -> dict[str, float | None]:
    """Measure residual BCG and posterior alpha before ICA at fixed R timings."""
    start, stop = round(0.08 * fs), round(0.44 * fs)
    valid = events[(events >= round(0.2 * fs)) & (events + stop <= data.shape[1])]
    rms = None
    if valid.size:
        response = data[:, valid[:, None] + np.arange(start, stop)].mean(axis=1)
        response -= response.mean(axis=-1, keepdims=True)
        rms = float(np.median(np.sqrt(np.mean(response**2, axis=-1))) * 1e6)

    # This downsampled copy is solely for the correlation metric.
    ratio = Fraction(fs / ecg_fs).limit_denominator(10_000)
    reference = resample_poly(ecg, ratio.numerator, ratio.denominator)
    n = min(reference.size, data.shape[-1])
    reference = reference[:n] - np.mean(reference[:n])
    correlations = []
    lag = min(round(0.4 * fs), n - 1)
    for channel in data[:, :n]:
        centered = channel - channel.mean()
        norm = np.linalg.norm(centered) * np.linalg.norm(reference)
        if norm:
            cross = correlate(centered, reference, method="fft")
            correlations.append(np.max(np.abs(cross[n - 1 - lag:n + lag])) / norm)

    alpha = None
    if posterior and data.shape[-1] >= round(fs):
        frequencies, power = welch(data[posterior] * 1e6, fs=fs, nperseg=min(round(4 * fs), data.shape[-1]))
        band = (frequencies >= 8) & (frequencies <= 12)
        alpha = float(np.median(np.trapezoid(power[:, band], frequencies[band], axis=-1)))
    return {
        "r_locked_rms_uv": rms,
        "median_max_abs_ecg_correlation": float(np.median(correlations)) if correlations else None,
        "posterior_alpha_uv2": alpha,
    }
