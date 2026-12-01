"""Channel and interval quality checks for the EEG entering ICA."""

from __future__ import annotations

import mne
import numpy as np
import json
from pathlib import Path

from .preprocessing_paths import AAS_ICA_QUALITY_VERSION

MOVEMENT_DESCRIPTION = "BAD_movement"


def save_manual_annotations(raw, path, recording_id):
    """Persist manual annotations in sample-relative seconds, with alignment checks."""
    entries = [
        {"start": float(onset - raw.first_time), "duration": float(duration),
         "description": str(description), "channels": list(channels)}
        for onset, duration, description, channels in zip(
            raw.annotations.onset, raw.annotations.duration,
            raw.annotations.description, raw.annotations.ch_names,
        )
        if description != "BAD_movement_auto"
    ]
    payload = {
        "recording_id": recording_id, "sfreq": float(raw.info["sfreq"]),
        "first_samp": int(raw.first_samp), "n_times": int(raw.n_times),
        "annotations": entries,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_manual_annotations(raw, path, recording_id):
    """Restore reviewed annotations while retaining automatic movement marks."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = (recording_id, float(raw.info["sfreq"]), int(raw.first_samp), int(raw.n_times))
    actual = tuple(payload[key] for key in ("recording_id", "sfreq", "first_samp", "n_times"))
    if actual != expected:
        raise ValueError("Manual annotations belong to a different recording or crop.")
    entries = payload["annotations"]
    duration_sec = raw.n_times / raw.info["sfreq"]
    for entry in entries:
        if (not np.isfinite([entry["start"], entry["duration"]]).all()
                or entry["start"] < 0 or entry["duration"] < 0
                or entry["start"] + entry["duration"] > duration_sec + 1e-6):
            raise ValueError("Manual annotation outside the recording.")
        if not set(entry["channels"]).issubset(raw.ch_names):
            raise ValueError("Manual annotation refers to unavailable channels.")
    raw.annotations.delete(np.flatnonzero(raw.annotations.description != "BAD_movement_auto"))
    for entry in entries:
        raw.annotations.append(
            entry["start"] + raw.first_time, entry["duration"], entry["description"],
            ch_names=[tuple(entry["channels"])],
        )


def _movement_intervals(raw, names, window_sec, mad_multiplier, channel_fraction):
    fs = raw.info["sfreq"]
    width = max(2, round(window_sec * fs))
    data = raw.get_data(picks=names)
    starts = np.arange(0, raw.n_times, width)
    amplitudes = np.maximum.reduceat(data, starts, axis=1) - np.minimum.reduceat(data, starts, axis=1)
    usable = np.isfinite(amplitudes).all(axis=1) & (np.median(amplitudes, axis=1) > 0)
    if usable.sum() < 2 or starts.size < 3:
        return []
    amplitudes = amplitudes[usable]
    typical = np.median(amplitudes, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(amplitudes - typical), axis=1, keepdims=True)
    limit = typical + mad_multiplier * np.maximum(mad, 0.1 * typical)
    affected = np.mean(amplitudes > limit, axis=0) >= channel_fraction
    edges = np.flatnonzero(np.diff(np.r_[False, affected, False]))
    return [(left * width, min(right * width, raw.n_times)) for left, right in edges.reshape(-1, 2)]


def add_movement_annotations(raw, intervals_sec, description=MOVEMENT_DESCRIPTION):
    """Append intervals specified in seconds relative to the first sample."""
    if intervals_sec:
        onset, stop = np.asarray(intervals_sec, dtype=float).T
        raw.annotations.append(onset + raw.first_time, stop - onset, description)


def assess_ica_input(raw, names):
    """Annotate widespread transients and report channels to omit from ICA."""
    from autoreject import AutoReject
    from pyprep import NoisyChannels

    fs = raw.info["sfreq"]
    settings = {
        "movement_window_sec": 0.25,
        "movement_mad_multiplier": 8.0,
        "movement_channel_fraction": 0.50,
        "autoreject_window_sec": 1.0,
        "autoreject_min_fraction": 0.20,
        "autoreject_min_windows": 3,
    }
    existing_bads = set(raw.info["bads"]) & set(names)
    candidates = [name for name in names if name not in existing_bads]
    if len(candidates) < 2:
        raise ValueError("Fewer than two EEG channels remain after excluding previously marked channels.")
    intervals = _movement_intervals(
        raw, candidates, settings["movement_window_sec"], settings["movement_mad_multiplier"],
        settings["movement_channel_fraction"],
    )
    movement_sec = [[left / fs, right / fs] for left, right in intervals]
    add_movement_annotations(raw, movement_sec)

    eeg = raw.copy().pick(candidates)
    locations = np.array([channel["loc"][:3] for channel in eeg.info["chs"]])
    has_positions = bool(np.isfinite(locations).all() and np.all(np.linalg.norm(locations, axis=1) > 0))
    clean_samples = eeg.get_data(picks=[0], reject_by_annotation="omit", verbose="ERROR").shape[1]
    if clean_samples < fs:
        raise ValueError("Less than one second of EEG remains for channel assessment after annotations.")
    prep = NoisyChannels(eeg, random_state=97, reject_by_annotation="omit", ransac=False)
    prep.find_all_bads()
    ransac_status = "missing_positions_or_less_than_five_clean_seconds"
    if has_positions and clean_samples >= 5 * fs:
        try:
            prep.find_bad_by_ransac()
            ransac_status = "ok"
        except OSError as error:
            if not str(error).startswith(("Too few channels", "Too many noisy channels")):
                raise
            ransac_status = str(error)
    reasons = {
        criterion: sorted(channels)
        for criterion, channels in prep.get_bads(as_dict=True).items()
        if channels and criterion != "bad_all"
    }
    prep_bads = set(prep.get_bads())
    unusable = set(prep.bad_by_nan) | set(prep.bad_by_flat)
    picks = [name for name in candidates if name not in unusable]
    local = {}
    n_windows = 0
    autoreject_status = "ok"
    if has_positions and len(picks) >= 3:
        epochs = mne.make_fixed_length_epochs(
            eeg.copy().pick(picks), duration=settings["autoreject_window_sec"],
            preload=True, reject_by_annotation=True, verbose="ERROR",
        )
        n_windows = len(epochs)
        if n_windows >= 5:
            model = AutoReject(n_interpolate=[1, min(4, len(picks) - 1)],
                               cv=5, random_state=97, verbose=False)
            model.fit(epochs)
            log = model.get_reject_log(epochs)
            for name, count in zip(log.ch_names, np.count_nonzero(log.labels > 0, axis=0)):
                local[name] = {
                    "flagged_windows": int(count),
                    "fraction": float(count / n_windows),
                    "threshold_uv": float(model.threshes_[name] * 1e6),
                }
        else:
            autoreject_status = "fewer_than_five_clean_windows"
    else:
        autoreject_status = "missing_positions_or_fewer_than_three_channels"
    persistent = {
        name for name, stats in local.items()
        if stats["fraction"] >= settings["autoreject_min_fraction"]
        and stats["flagged_windows"] >= settings["autoreject_min_windows"]
    }
    excluded = existing_bads | unusable | (prep_bads & persistent)
    selected = [name for name in names if name not in excluded]
    if len(selected) < 2:
        raise ValueError(f"Fewer than two EEG channels remain for ICA after quality checks: {sorted(excluded)}")
    raw.info["bads"] = list(dict.fromkeys([*raw.info["bads"], *(name for name in names if name in excluded)]))
    return selected, {
        "version": AAS_ICA_QUALITY_VERSION,
        "settings": settings,
        "movement_intervals_sec": movement_sec,
        "pyprep_ransac_status": ransac_status,
        "pyprep_reasons": reasons,
        "autoreject_status": autoreject_status,
        "autoreject_windows": n_windows,
        "autoreject_channels": local,
        "autoreject_persistent": sorted(persistent),
        "previously_marked": sorted(existing_bads),
        "candidate_channels": [name for name in names if name in existing_bads | prep_bads | persistent],
        "excluded_channels": [name for name in names if name in excluded],
        "ica_channels": selected,
    }
