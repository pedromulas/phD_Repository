"""Shared EEG filtering and native cardiac reference preparation."""

from __future__ import annotations

import mne
import numpy as np

from .aas_ga import subtract_volume_gradient, tr_to_samples
from .eeg_channel_names import ecg_channel_names


def _notch_frequencies(slice_frequency_hz: float, high_hz: float) -> list[float]:
    frequencies = [26.0, 60.0]
    harmonic = slice_frequency_hz
    while harmonic < high_hz:
        frequencies.append(harmonic)
        harmonic += slice_frequency_hz
    return sorted({round(frequency, 8) for frequency in frequencies if frequency < high_hz})


def _trailing_zero_samples(raw: mne.io.BaseRaw) -> int:
    """Count terminal padding shared by all channels after the last valid sample."""
    block_size = 4096
    n_times = int(raw.n_times)
    for stop in range(n_times, 0, -block_size):
        start = max(0, stop - block_size)
        nonzero = np.flatnonzero(np.any(raw.get_data(start=start, stop=stop) != 0, axis=0))
        if nonzero.size:
            valid_samples = start + int(nonzero[-1]) + 1
            trailing = n_times - valid_samples
            return trailing if trailing >= 2 and valid_samples >= 2 else 0
    return 0


def _filter_and_resample(
    raw: mne.io.BaseRaw, eeg_names: list[str], *, low_hz: float, high_hz: float,
    slice_frequency_hz: float, downsample_hz: float, trailing_zero_samples: int,
    ecg_channel: str | None = None,
) -> tuple[mne.io.BaseRaw, list[float]]:
    """Filter the acquired EEG before downsampling, excluding terminal zero padding."""
    filtered = raw.copy().load_data()
    fs = float(filtered.info["sfreq"])
    if trailing_zero_samples:
        filtered.crop(tmax=(filtered.n_times - trailing_zero_samples - 1) / fs)

    filtered.filter(low_hz, high_hz, picks=eeg_names, method="fir", verbose="ERROR")
    notches = [frequency for frequency in _notch_frequencies(slice_frequency_hz, high_hz) if frequency < fs / 2]
    if notches:
        filtered.notch_filter(notches, picks=eeg_names, method="fir", verbose="ERROR")
    if 0 < downsample_hz < fs:
        cardiac = ecg_channel_names(raw, ecg_channel)
        if cardiac:
            filtered.drop_channels(cardiac)
        filtered.resample(downsample_hz, npad="auto", verbose="ERROR")
    return filtered, notches


def prepare_cardiac_tracks(
    raw: mne.io.BaseRaw, eeg_names: list[str], tr_sec: float, *,
    ecg_channel: str | None = None, start: int = 0, stop: int | None = None,
) -> tuple[mne.io.BaseRaw | None, mne.io.BaseRaw | None]:
    """Estimate cardiac-channel gradient using only EEG for lag estimation."""
    cardiac = ecg_channel_names(raw, ecg_channel)
    if not cardiac:
        return None, None
    original = raw.copy().pick(cardiac)
    corrected = original.copy().load_data()
    fs = float(raw.info["sfreq"])
    stop = raw.n_times if stop is None else stop
    period = tr_to_samples(tr_sec, fs)
    if stop - start >= 2 * period:
        # Keep a majority of EEG channels for matching and coverage validation.
        picks = np.linspace(0, len(eeg_names) - 1, min(7, len(eeg_names)), dtype=int)
        references = [eeg_names[i] for i in picks]
        data = raw.get_data(picks=references + cardiac, start=start, stop=stop)
        cleaned, _ = subtract_volume_gradient(
            data, period, fs, refine_onset=True, reference_picks=range(len(references)),
        )
        corrected._data[:, start:stop] = cleaned[len(references):]
    return original, corrected


def cardiac_archive(original: mne.io.BaseRaw | None, corrected: mne.io.BaseRaw | None) -> dict:
    """Return both cardiac tracks at the original rate for an NPZ archive."""
    if original is None:
        return {}
    return {
        "ecg_signal": original.get_data(),
        "ecg_ga_corrected": corrected.get_data(),
        "ecg_fs": float(original.info["sfreq"]),
        "ecg_first_samp": int(original.first_samp),
        "ecg_channel_names": np.asarray(original.ch_names),
    }


def cardiac_event_samples(cardiac: mne.io.BaseRaw, eeg: mne.io.BaseRaw, name: str) -> np.ndarray:
    """Map native ECG detections onto an EEG grid with the same recording origin."""
    events, _, _ = mne.preprocessing.find_ecg_events(cardiac, ch_name=name, verbose="ERROR")
    times = (events[:, 0] - cardiac.first_samp) / float(cardiac.info["sfreq"])
    return np.rint(times * float(eeg.info["sfreq"])).astype(int)


def trimmed_input_crop(crop_info: dict, trailing: int, fs: float) -> dict:
    """Describe the retained source interval before EEG resampling."""
    if not trailing:
        return crop_info
    stop = int(crop_info["original_stop_sample"]) - trailing
    return {
        **crop_info, "applied": True, "original_stop_sample": stop, "stop_sec": stop / fs,
        "duration_sec": (stop - int(crop_info["original_start_sample"])) / fs,
        "trailing_zero_samples_removed": trailing,
    }
