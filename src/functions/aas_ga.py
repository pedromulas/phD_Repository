from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.signal import correlate, correlation_lags


ArrayLike = np.ndarray


def tr_to_samples(TR: float, fs: float) -> int:
    """Convert the MRI repetition time from seconds to samples.

    Parameters
    ----------
    TR
        Repetition time in seconds.
    fs
        EEG sampling frequency in Hz.

    Returns
    -------
    int
        Number of EEG samples contained in one TR.

    Raises
    ------
    ValueError
        If ``TR`` or ``fs`` are not strictly positive, or if the rounded number
        of samples is smaller than one.
    """
    if TR <= 0:
        raise ValueError("TR must be strictly positive.")
    if fs <= 0:
        raise ValueError("fs must be strictly positive.")

    samples = int(round(TR * fs))
    if samples < 1:
        raise ValueError("TR * fs must correspond to at least one sample.")
    return samples


def _as_2d(signal: ArrayLike) -> tuple[np.ndarray, bool]:
    """Return the signal as ``(n_channels, n_samples)`` and whether it was 1D."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim == 1:
        return signal[np.newaxis, :], True
    if signal.ndim == 2:
        return signal, False
    raise ValueError("signal must be a 1D or 2D NumPy array.")


def _validate_offset(offset: int, T_samples: int) -> None:
    if T_samples <= 0:
        raise ValueError("T_samples must be strictly positive.")
    if offset < 0 or offset >= T_samples:
        raise ValueError("offset must satisfy 0 <= offset < T_samples.")


def _reference_channel_data(signal: ArrayLike, reference_channel: int) -> np.ndarray:
    """Extract one reference channel from a 1D or 2D signal."""
    signal_2d, was_1d = _as_2d(signal)
    if reference_channel < 0 or reference_channel >= signal_2d.shape[0]:
        raise ValueError("reference_channel is out of bounds.")
    if was_1d and reference_channel != 0:
        raise ValueError("reference_channel must be 0 for 1D signals.")
    return signal_2d[reference_channel]


def segment_signal(signal: ArrayLike, T_samples: int, offset: int) -> np.ndarray:
    """Segment a continuous signal into TR-sized epochs.

    Parameters
    ----------
    signal
        EEG array with shape ``(n_samples,)`` or ``(n_channels, n_samples)``.
    T_samples
        Number of samples per TR.
    offset
        Starting offset, in samples, of the first TR boundary.

    Returns
    -------
    np.ndarray
        Segments with shape ``(n_segments, T_samples)`` for 1D input or
        ``(n_channels, n_segments, T_samples)`` for 2D input.

    Raises
    ------
    ValueError
        If the signal is too short to contain at least one complete segment.
    """
    _validate_offset(offset, T_samples)
    signal_2d, was_1d = _as_2d(signal)
    n_channels, n_samples = signal_2d.shape

    usable_samples = n_samples - offset
    n_segments = usable_samples // T_samples
    if n_segments < 1:
        raise ValueError("The signal is too short to extract one full segment.")

    trimmed = signal_2d[:, offset : offset + n_segments * T_samples]
    segmented = trimmed.reshape(n_channels, n_segments, T_samples)
    if was_1d:
        return segmented[0]
    return segmented


def compute_alignment_score(segments: ArrayLike) -> float:
    """Compute a segment consistency score based on time-wise variance.

    Lower scores indicate that the segments are better aligned.

    Parameters
    ----------
    segments
        2D array with shape ``(n_segments, T_samples)``.

    Returns
    -------
    float
        Mean variance across time points.
    """
    segments = np.asarray(segments, dtype=np.float64)
    if segments.ndim != 2:
        raise ValueError("segments must have shape (n_segments, T_samples).")
    if segments.shape[0] < 2:
        return float(np.inf)
    return float(np.mean(np.var(segments, axis=0, ddof=0)))


def find_best_offset(
    signal: ArrayLike,
    T_samples: int,
    reference_channel: int = 0,
) -> int:
    """Estimate the TR offset that best aligns gradient artifact repetitions.

    The optimal offset is defined as the one minimizing the average variance
    across TR-sized segments in the chosen reference channel.

    Parameters
    ----------
    signal
        EEG array with shape ``(n_samples,)`` or ``(n_channels, n_samples)``.
    T_samples
        Number of samples per TR.
    reference_channel
        Channel used to estimate the optimal offset for multichannel data.

    Returns
    -------
    int
        Optimal offset in samples, constrained to ``[0, T_samples)``.
    """
    reference = _reference_channel_data(signal, reference_channel)
    best_offset = 0
    best_score = np.inf

    for offset in range(T_samples):
        try:
            segments = segment_signal(reference, T_samples, offset)
        except ValueError:
            continue
        score = compute_alignment_score(segments)
        if score < best_score:
            best_score = score
            best_offset = offset

    if not np.isfinite(best_score):
        raise ValueError("Unable to estimate offset from the provided signal.")
    return best_offset


def compute_template(segments: ArrayLike) -> np.ndarray:
    """Compute the average artifact template across segments.

    Parameters
    ----------
    segments
        2D array with shape ``(n_segments, T_samples)``.

    Returns
    -------
    np.ndarray
        Template with shape ``(T_samples,)``.
    """
    segments = np.asarray(segments, dtype=np.float64)
    if segments.ndim != 2:
        raise ValueError("segments must have shape (n_segments, T_samples).")
    if segments.shape[0] < 1:
        raise ValueError("At least one segment is required.")
    return np.mean(segments, axis=0)


def _fixed_window_bounds(n_segments: int, center_idx: int, window_size: int) -> tuple[int, int]:
    """Return fixed-size window bounds, shifting the window at the edges."""
    if window_size < 1:
        raise ValueError("window_size must be at least 1.")
    if window_size > n_segments:
        return 0, n_segments

    half_window = window_size // 2
    start = center_idx - half_window
    stop = start + window_size

    if start < 0:
        start = 0
        stop = window_size
    elif stop > n_segments:
        stop = n_segments
        start = n_segments - window_size

    return start, stop


def shift_signal(signal: ArrayLike, lag: int) -> np.ndarray:
    """Shift a 1D signal using zero padding instead of circular wrapping.

    Parameters
    ----------
    signal
        Input 1D array.
    lag
        Integer lag in samples. Positive values delay the signal to the right.
        Negative values advance the signal to the left.

    Returns
    -------
    np.ndarray
        Shifted signal with the same shape as the input.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("signal must be 1D.")

    shifted = np.zeros_like(signal)
    if lag == 0:
        shifted[:] = signal
        return shifted

    n_samples = signal.shape[0]
    if abs(lag) >= n_samples:
        return shifted

    if lag > 0:
        shifted[lag:] = signal[:-lag]
    else:
        shifted[:lag] = signal[-lag:]
    return shifted


def _best_lag_for_segment(
    segment: np.ndarray,
    template: np.ndarray,
    max_lag: int | None = None,
) -> int:
    """Estimate the lag that best matches one segment to the template."""
    segment = np.asarray(segment, dtype=np.float64)
    template = np.asarray(template, dtype=np.float64)

    segment_centered = segment - np.mean(segment)
    template_centered = template - np.mean(template)

    corr = correlate(segment_centered, template_centered, mode="full", method="auto")
    lags = correlation_lags(segment_centered.size, template_centered.size, mode="full")

    if max_lag is not None:
        if max_lag < 0:
            raise ValueError("max_lag must be non-negative.")
        mask = np.abs(lags) <= max_lag
        corr = corr[mask]
        lags = lags[mask]

    if corr.size == 0:
        return 0
    return int(lags[np.argmax(corr)])


def realign_segments(
    segments: ArrayLike,
    template: ArrayLike,
    max_lag: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Realign segments to a template using cross-correlation.

    Parameters
    ----------
    segments
        2D array with shape ``(n_segments, T_samples)``.
    template
        Reference template with shape ``(T_samples,)``.
    max_lag
        Optional maximum allowed lag in samples. Restricting the search is
        often useful in practice to avoid implausibly large shifts.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Realigned segments and the estimated lag for each segment. The shift
        applied to each segment is ``-lag``.
    """
    segments = np.asarray(segments, dtype=np.float64)
    template = np.asarray(template, dtype=np.float64)
    if segments.ndim != 2:
        raise ValueError("segments must have shape (n_segments, T_samples).")
    if template.ndim != 1:
        raise ValueError("template must be 1D.")
    if segments.shape[1] != template.shape[0]:
        raise ValueError("Segment length and template length must match.")

    n_segments = segments.shape[0]
    aligned = np.empty_like(segments)
    lags = np.zeros(n_segments, dtype=int)

    for idx in range(n_segments):
        lag = _best_lag_for_segment(segments[idx], template, max_lag=max_lag)
        aligned[idx] = shift_signal(segments[idx], -lag)
        lags[idx] = lag

    return aligned, lags


def iterative_realignment(
    segments: ArrayLike,
    n_iter: int = 5,
    max_lag: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Iteratively refine segment alignment and the artifact template.

    Parameters
    ----------
    segments
        2D array with shape ``(n_segments, T_samples)``.
    n_iter
        Number of template-refinement iterations.
    max_lag
        Optional maximum allowed lag in samples for each realignment step.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Final aligned segments, the final template, and cumulative lags.
    """
    segments = np.asarray(segments, dtype=np.float64)
    if segments.ndim != 2:
        raise ValueError("segments must have shape (n_segments, T_samples).")
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1.")

    aligned = segments.copy()
    cumulative_lags = np.zeros(aligned.shape[0], dtype=int)

    for _ in range(n_iter):
        template = compute_template(aligned)
        aligned, lags = realign_segments(aligned, template, max_lag=max_lag)
        cumulative_lags += lags

    final_template = compute_template(aligned)
    return aligned, final_template, cumulative_lags


def apply_aas(
    segments: ArrayLike,
    window_size: int = 21,
    variance_threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply sliding-window Average Artifact Subtraction to aligned segments.

    Parameters
    ----------
    segments
        2D array with shape ``(n_segments, T_samples)``.
    window_size
        Number of neighboring segments used to build the local artifact
        template. A fixed-size window is used whenever possible, shifting
        toward the signal interior at the edges.
    variance_threshold
        Optional upper bound on the local alignment score. If the neighboring
        segments inside the window are too inconsistent and the score exceeds
        this threshold, the corresponding segment is left unchanged.
    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Cleaned segments, local templates, local variance scores, and a
        boolean mask indicating which segments were actually cleaned.
    """
    segments = np.asarray(segments, dtype=np.float64)
    if segments.ndim != 2:
        raise ValueError("segments must have shape (n_segments, T_samples).")
    if window_size < 1:
        raise ValueError("window_size must be at least 1.")
    if variance_threshold is not None and variance_threshold < 0:
        raise ValueError("variance_threshold must be non-negative or None.")
    n_segments, T_samples = segments.shape

    cleaned = np.empty_like(segments)
    templates = np.empty((n_segments, T_samples), dtype=np.float64)
    local_scores = np.empty(n_segments, dtype=np.float64)
    cleaned_mask = np.zeros(n_segments, dtype=bool)

    for idx in range(n_segments):
        start, stop = _fixed_window_bounds(n_segments, idx, window_size)
        window_segments = segments[start:stop]
        local_template = np.mean(window_segments, axis=0)
        local_score = compute_alignment_score(window_segments)

        templates[idx] = local_template
        local_scores[idx] = local_score

        if variance_threshold is not None and local_score > variance_threshold:
            cleaned[idx] = segments[idx]
            continue

        cleaned[idx] = segments[idx] - local_template
        cleaned_mask[idx] = True

    return cleaned, templates, local_scores, cleaned_mask


def reconstruct_signal(
    segments: ArrayLike,
    original_length: int,
    offset: int,
) -> np.ndarray:
    """Reconstruct a continuous signal from TR-sized segments.

    Samples before ``offset`` and after the last complete segment are filled
    with zeros because they are not covered by the segmented representation.

    Parameters
    ----------
    segments
        Segmented data with shape ``(n_segments, T_samples)`` or
        ``(n_channels, n_segments, T_samples)``.
    original_length
        Desired number of samples in the reconstructed continuous signal.
    offset
        Sample index where the first segment starts.

    Returns
    -------
    np.ndarray
        Reconstructed signal with shape ``(original_length,)`` for 2D input or
        ``(n_channels, original_length)`` for 3D input.
    """
    segments = np.asarray(segments, dtype=np.float64)
    if original_length < 1:
        raise ValueError("original_length must be positive.")

    if segments.ndim == 2:
        n_segments, T_samples = segments.shape
        _validate_offset(offset, T_samples)
        reconstructed = np.zeros(original_length, dtype=np.float64)
        usable = min(n_segments * T_samples, max(0, original_length - offset))
        if usable > 0:
            reconstructed[offset : offset + usable] = segments.reshape(-1)[:usable]
        return reconstructed

    if segments.ndim == 3:
        n_channels, n_segments, T_samples = segments.shape
        _validate_offset(offset, T_samples)
        reconstructed = np.zeros((n_channels, original_length), dtype=np.float64)
        usable = min(n_segments * T_samples, max(0, original_length - offset))
        if usable > 0:
            reconstructed[:, offset : offset + usable] = segments.reshape(n_channels, -1)[:, :usable]
        return reconstructed

    raise ValueError("segments must have shape (n_segments, T) or (n_channels, n_segments, T).")


def _template_on_target(
    segments: np.ndarray, neighbors: np.ndarray, lags: np.ndarray, target_lag: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a robust template from the measured overlap on the target's grid."""
    period = segments.shape[-1]
    shifts = target_lag - lags[neighbors]
    if not np.any(shifts):
        template = np.median(segments[:, neighbors, :], axis=1)
        template -= template.mean(axis=1, keepdims=True)
        return template, np.ones(period, dtype=bool)

    aligned = np.full((segments.shape[0], neighbors.size, period), np.nan)
    valid = np.zeros(period, dtype=bool)
    for index, (neighbor, shift) in enumerate(zip(neighbors, shifts)):
        start, stop = max(0, shift), min(period, period + shift)
        if start < stop:
            aligned[:, index, start:stop] = segments[:, neighbor, start - shift : stop - shift]
            valid[start:stop] = True

    template = np.zeros((segments.shape[0], period))
    if valid.any():
        # Retain the target's DC level when subtracting the periodic pattern.
        values = np.nanmedian(aligned[:, :, valid], axis=1)
        template[:, valid] = values - values.mean(axis=1, keepdims=True)
    return template, valid


def _validate_gradient_coverage(
    signal: np.ndarray, correction: np.ndarray, coverage: np.ndarray, fs: float,
    phase_changes: Sequence[int] = (), tail_start: int | None = None,
    *, refine_onset: bool = False,
) -> np.ndarray:
    """Keep only intervals with gradient-like activity matching the template."""
    window = max(2, round(0.1 * fs))
    supported = np.zeros_like(coverage)
    valid_pairs = coverage[:-1] & coverage[1:]
    tail_start = coverage.size if tail_start is None else tail_start
    tail_window = max(3, round(0.02 * fs))
    active_intervals = np.unique(np.r_[0, phase_changes, tail_start, coverage.size].astype(int))
    intervals = (
        (begin, end, tail_window if begin >= tail_start else window)
        for begin, end in zip(active_intervals[:-1], active_intervals[1:])
    )
    blocks = (
        (start, min(start + size, end), end)
        for begin, end, size in intervals
        for start in range(begin, end, size)
    )
    def matches(start: int, sample_stop: int, interval_end: int) -> bool:
        stop = min(sample_stop, interval_end - 1)
        valid = valid_pairs[start:stop]
        if np.count_nonzero(valid) < 2:
            return False
        # Compare the local waveform without letting isolated EEG spikes dominate the decision.
        observed = np.diff(signal[:, start : stop + 1], axis=1)[:, valid]
        expected = np.diff(correction[:, start : stop + 1], axis=1)[:, valid]
        limit = 2 * np.max(np.abs(expected), axis=1, keepdims=True)
        observed = np.clip(observed, -limit, limit)
        cross = np.sum(observed * expected, axis=1)
        expected_power = np.sum(expected**2, axis=1)
        norm = np.sqrt(np.sum(observed**2, axis=1) * expected_power)
        match = np.divide(cross, norm, out=np.zeros_like(cross), where=norm > 0)
        gain = np.divide(cross, expected_power, out=np.zeros_like(cross), where=expected_power > 0)
        return np.median(match) >= 0.5 and np.median(gain) >= 0.5

    fine_window = max(3, round(0.005 * fs))
    for start, sample_stop, interval_end in blocks:
        if matches(start, sample_stop, interval_end):
            supported[start:sample_stop] = True
        elif start >= tail_start and start > 0 and supported[start - 1]:
            # Refine the last matching prefix when a window straddles scanner shutoff.
            for left in range(start, sample_stop, fine_window):
                right = min(left + fine_window, sample_stop)
                if not matches(left, right, interval_end):
                    break
                supported[left:right] = True
    if refine_onset:
        covered = np.flatnonzero(supported & coverage)
        if covered.size:
            onset = int(covered[0])
            preceding = max(0, onset - window)
            for right in range(onset, preceding, -fine_window):
                left = max(preceding, right - fine_window)
                if not matches(left, right, onset + 1):
                    break
                supported[left:right] = True
    return coverage & supported


def _refine_phase_transitions(
    signal: np.ndarray,
    segments: np.ndarray,
    correction: np.ndarray,
    coverage: np.ndarray,
    groups: np.ndarray,
    reliable: np.ndarray,
    lags: np.ndarray,
    reference_picks: np.ndarray,
    window_size: int,
    min_shift: int,
) -> list[dict[str, int]]:
    """Locate phase changes inside volumes using templates from both sides."""
    period = segments.shape[-1]
    transitions = []
    for left, boundary, right in zip(groups[:-2], groups[1:-1], groups[2:]):
        # Keep the two volumes being evaluated out of both reference templates.
        before = np.flatnonzero(reliable[left : boundary - 1]) + left
        after = np.flatnonzero(reliable[boundary + 1 : right]) + boundary + 1
        if min(before.size, after.size) < 2:
            continue
        before = before[-window_size:]
        after = after[:window_size]
        early, early_valid = _template_on_target(segments, before, lags, round(np.median(lags[before])))
        late, late_valid = _template_on_target(segments, after, lags, round(np.median(lags[after])))
        if not (early_valid.all() and late_valid.all()):
            continue

        start = (boundary - 1) * period
        stop = (boundary + 1) * period
        observed = np.diff(signal[reference_picks, start:stop], axis=1)
        early_diff = np.diff(np.tile(early[reference_picks], (1, 2)), axis=1)
        late_diff = np.diff(np.tile(late[reference_picks], (1, 2)), axis=1)
        scale = np.maximum(
            np.quantile(np.maximum(np.abs(early_diff), np.abs(late_diff)), 0.9, axis=1, keepdims=True),
            np.finfo(float).eps,
        )
        early_error = np.median(np.minimum(((observed - early_diff) / scale) ** 2, 4), axis=0)
        late_error = np.median(np.minimum(((observed - late_diff) / scale) ** 2, 4), axis=0)
        costs = late_error.sum() + np.r_[0, np.cumsum(early_error - late_error)]
        split = int(np.argmin(costs))
        if abs(split - period) < min_shift or costs[split] >= 0.95 * costs[period]:
            continue

        begin, end = sorted((split, period))
        template = late if split < period else early
        correction[:, start + begin : start + end] = template[:, np.arange(begin, end) % period]
        coverage[start + begin : start + end] = True
        transitions.append({"nominal_sample": int(boundary * period), "refined_sample": int(start + split)})
    return transitions


def subtract_volume_gradient(
    signal: np.ndarray, period: int, fs: float, window_size: int = 21,
    *, refine_onset: bool = False, reference_picks: Sequence[int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Subtract local volume templates without shifting the recorded EEG."""
    segments = segment_signal(signal, period, offset=0)
    n_volumes = segments.shape[1]
    reference_picks = (
        np.linspace(0, segments.shape[0] - 1, min(7, segments.shape[0]), dtype=int)
        if reference_picks is None else np.asarray(reference_picks, dtype=int)
    )
    channel_lags = np.stack([iterative_realignment(segments[pick])[2] for pick in reference_picks])
    detected_lags = np.rint(np.median(channel_lags, axis=0)).astype(int)
    tolerance = max(1, round(0.010 * fs))
    agreement = (np.abs(channel_lags - detected_lags) <= tolerance).sum(axis=0)

    # Separate sustained phase changes while ignoring isolated lag spikes.
    padded = np.pad(detected_lags, 1, mode="edge")
    smooth_lags = np.median(np.stack((padded[:-2], padded[1:-1], padded[2:])), axis=0).astype(int)
    boundaries = np.flatnonzero(np.abs(np.diff(smooth_lags)) > tolerance) + 1
    reliable = (agreement > len(reference_picks) / 2) & (np.abs(detected_lags - smooth_lags) <= tolerance)
    lags = np.where(reliable, detected_lags, smooth_lags)

    correction = np.zeros_like(signal, dtype=float)
    coverage = np.zeros(signal.shape[1], dtype=bool)
    groups = np.r_[0, boundaries, n_volumes]
    for start, stop in zip(groups[:-1], groups[1:]):
        candidates = np.flatnonzero(reliable[start:stop]) + start
        if candidates.size < 2:
            continue
        for index in range(start, stop):
            # Exclude the target itself so unique EEG transients cannot enter its own template.
            neighbors = candidates[candidates != index]
            center = np.searchsorted(neighbors, index)
            left, right = _fixed_window_bounds(neighbors.size, center, window_size)
            template, valid = _template_on_target(segments, neighbors[left:right], lags, lags[index])
            block = slice(index * period, (index + 1) * period)
            correction[:, block] = template
            coverage[block] = valid

    transitions = _refine_phase_transitions(
        signal, segments, correction, coverage, groups, reliable, lags, reference_picks, window_size,
        min_shift=max(1, tolerance // 2),
    )

    tail_start = n_volumes * period
    tail = signal[:, tail_start:]
    tail_similarity = None
    if tail.shape[1] > 2 * tolerance and candidates.size >= 2:
        neighbors = candidates[-window_size:]
        final_lag = smooth_lags[-1]
        # Estimate phase near the preceding complete volume. The scanner may
        # stop within the tail, so later quiet EEG must not drive the fit.
        template, valid = _template_on_target(segments, neighbors, lags, final_lag)
        fit_stop = min(tail.shape[1] - tolerance, max(2 * tolerance, round(0.2 * fs)))
        positions = np.arange(tolerance, fit_stop)
        offsets = np.arange(-tolerance, tolerance + 1)
        positions = positions[np.all(valid[positions[None, :] - offsets[:, None]], axis=0)]
        if positions.size >= max(2, tolerance):
            observed = tail[reference_picks[:, None], positions]
            observed = observed - observed.mean(axis=1, keepdims=True)
            expected = template[reference_picks[:, None, None], positions[None, :] - offsets[:, None]]
            expected = expected - expected.mean(axis=-1, keepdims=True)
            numerator = np.sum(expected * observed[:, None, :], axis=-1)
            denominator = np.linalg.norm(expected, axis=-1) * np.linalg.norm(observed, axis=-1)[:, None]
            scores = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
            consensus = np.median(scores, axis=0)
            best = int(np.argmax(consensus))
            tail_similarity = float(consensus[best])
            if tail_similarity >= 0.5:
                template, valid = _template_on_target(segments, neighbors, lags, final_lag + offsets[best])
                correction[:, tail_start:] = template[:, :tail.shape[1]]
                coverage[tail_start:] = valid[:tail.shape[1]]

    proposed_coverage = int(coverage.sum())
    coverage = _validate_gradient_coverage(
        signal, correction, coverage, fs, [item["refined_sample"] for item in transitions], tail_start,
        refine_onset=refine_onset,
    )
    correction[:, ~coverage] = 0

    # Taper only the correction at transitions into and out of valid coverage.
    edges = np.flatnonzero(np.diff(np.r_[False, coverage, False]))
    for start, stop in zip(edges[::2], edges[1::2]):
        taper_length = min(tolerance, (stop - start) // 2)
        if taper_length:
            ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(taper_length) / taper_length)
            correction[:, start : start + taper_length] *= ramp
            end_length = min(taper_length, max(1, round(0.002 * fs))) if stop > tail_start else taper_length
            end_ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(end_length) / end_length)
            correction[:, stop - end_length : stop] *= end_ramp[::-1]

    return signal - correction, {
        "volume_lags_samples": lags.tolist(),
        "detected_volume_lags_samples": detected_lags.tolist(),
        "lag_agreement_channels": agreement.tolist(),
        "lag_reference_indices": reference_picks.tolist(),
        "phase_boundaries_volumes": boundaries.tolist(),
        "refined_phase_transitions": transitions,
        "covered_intervals_samples": edges.reshape(-1, 2).tolist(),
        "rejected_template_samples": proposed_coverage - int(coverage.sum()),
        "tail_samples": tail.shape[1],
        "tail_corrected_samples": int(coverage[tail_start:].sum()),
        "tail_match_correlation": tail_similarity,
        "transition_taper_samples": tolerance,
    }


def run_aas_pipeline(
    signal: ArrayLike,
    TR: float,
    fs: float,
    reference_channel: int = 0,
    n_iter: int = 5,
    window_size: int = 21,
    max_lag: int | None = None,
    variance_threshold: float | None = None,
    offset: int | None = None,
) -> dict[str, Any]:
    """Run the full trigger-free GA removal pipeline.

    Parameters
    ----------
    signal
        EEG array with shape ``(n_samples,)`` or ``(n_channels, n_samples)``.
    TR
        MRI repetition time in seconds.
    fs
        EEG sampling frequency in Hz.
    reference_channel
        Channel used to estimate offset and lags for multichannel data.
    n_iter
        Number of iterative realignment steps.
    window_size
        Number of neighboring segments used in sliding-window AAS.
    max_lag
        Optional maximum allowed lag in samples.
    variance_threshold
        Optional upper bound on the local variance score used to decide
        whether a segment should be cleaned or left unchanged.
    offset
        Optional fixed starting offset, in samples, of the first TR boundary.
        If ``None``, the offset is estimated from the input signal.
    Returns
    -------
    dict[str, Any]
        Dictionary containing the cleaned signal, alignment parameters, and
        intermediate arrays needed for inspection or debugging.
    """
    signal_2d, was_1d = _as_2d(signal)
    T_samples = tr_to_samples(TR, fs)
    if offset is None:
        offset = find_best_offset(signal_2d, T_samples, reference_channel=reference_channel)
    else:
        _validate_offset(offset, T_samples)

    segmented = segment_signal(signal_2d, T_samples, offset)
    reference_segments = segmented[reference_channel]
    aligned_reference, final_template, lags = iterative_realignment(
        reference_segments,
        n_iter=n_iter,
        max_lag=max_lag,
    )

    aligned_all = np.empty_like(segmented)
    for channel_idx in range(segmented.shape[0]):
        for seg_idx, lag in enumerate(lags):
            aligned_all[channel_idx, seg_idx] = shift_signal(segmented[channel_idx, seg_idx], -lag)

    cleaned_all = np.empty_like(aligned_all)
    local_templates = np.empty_like(aligned_all)
    local_scores = np.empty((aligned_all.shape[0], aligned_all.shape[1]), dtype=np.float64)
    cleaned_mask = np.zeros((aligned_all.shape[0], aligned_all.shape[1]), dtype=bool)
    for channel_idx in range(aligned_all.shape[0]):
        cleaned_channel, template_channel, score_channel, mask_channel = apply_aas(
            aligned_all[channel_idx],
            window_size=window_size,
            variance_threshold=variance_threshold,
        )
        cleaned_all[channel_idx] = cleaned_channel
        local_templates[channel_idx] = template_channel
        local_scores[channel_idx] = score_channel
        cleaned_mask[channel_idx] = mask_channel

    cleaned_signal = reconstruct_signal(cleaned_all, signal_2d.shape[1], offset)
    if was_1d:
        segmented_out = segmented[0]
        aligned_out = aligned_all[0]
        cleaned_segments_out = cleaned_all[0]
        cleaned_signal_out = cleaned_signal[0]
        local_templates_out = local_templates[0]
        local_scores_out = local_scores[0]
        cleaned_mask_out = cleaned_mask[0]
    else:
        segmented_out = segmented
        aligned_out = aligned_all
        cleaned_segments_out = cleaned_all
        cleaned_signal_out = cleaned_signal
        local_templates_out = local_templates
        local_scores_out = local_scores
        cleaned_mask_out = cleaned_mask

    return {
        "cleaned_signal": cleaned_signal_out,
        "offset": offset,
        "T_samples": T_samples,
        "lags": lags,
        "segmented_signal": segmented_out,
        "aligned_segments": aligned_out,
        "cleaned_segments": cleaned_segments_out,
        "final_reference_template": final_template,
        "local_templates": local_templates_out,
        "local_alignment_scores": local_scores_out,
        "cleaned_segment_mask": cleaned_mask_out,
        "aligned_reference_segments": aligned_reference,
    }
