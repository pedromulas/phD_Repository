"""GA-AAS, BCG-AAS and ICA cleaning strategy for simultaneous EEG-fMRI."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import mne
import numpy as np

try:
    from functions.eeg_channel_names import ecg_channel_names, read_raw_eeglab
    from functions.eeg_preprocessing import (
        _filter_and_resample, _trailing_zero_samples, cardiac_archive, cardiac_event_samples,
        prepare_cardiac_tracks, trimmed_input_crop,
    )
    from functions.eeg_quality import assess_ica_input
    from functions.aas_ga import subtract_volume_gradient, tr_to_samples
    from functions.appear_utils import apply_event_locked_aas, load_subject_fmri_acquisition
    from functions.gradient_sync import NoSustainedGradientError, detect_gradient_artifact_start
    from functions.ica_conventional import apply_conventional_ica
    from functions.preprocessing_paths import (
        AAS_BCG_RECONSTRUCTION, AAS_GRADIENT_RECONSTRUCTION, AAS_GRADIENT_SEGMENTATION,
        EEG_CHANNEL_NOMENCLATURE, preprocessing_output_path,
    )
    from functions.preprocessing_window import crop_mne_raw
except ModuleNotFoundError:  # pragma: no cover - direct execution convenience
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from functions.eeg_channel_names import ecg_channel_names, read_raw_eeglab
    from functions.eeg_preprocessing import (
        _filter_and_resample, _trailing_zero_samples, cardiac_archive, cardiac_event_samples,
        prepare_cardiac_tracks, trimmed_input_crop,
    )
    from functions.eeg_quality import assess_ica_input
    from functions.aas_ga import subtract_volume_gradient, tr_to_samples
    from functions.appear_utils import apply_event_locked_aas, load_subject_fmri_acquisition
    from functions.gradient_sync import NoSustainedGradientError, detect_gradient_artifact_start
    from functions.ica_conventional import apply_conventional_ica
    from functions.preprocessing_paths import (
        AAS_BCG_RECONSTRUCTION, AAS_GRADIENT_RECONSTRUCTION, AAS_GRADIENT_SEGMENTATION,
        EEG_CHANNEL_NOMENCLATURE, preprocessing_output_path,
    )
    from functions.preprocessing_window import crop_mne_raw


DEFAULT_EEG_ROOT = Path("data/raw/Dataset1/Simultaneous_EEG_fMRI/BIDS_dataset_EEG")
DEFAULT_FMRI_ROOT = Path("data/raw/Dataset1/Simultaneous_EEG_fMRI/BIDS_dataset_MRI")
_AUXILIARY_TOKENS = ("ECG", "EKG", "VREF", "TRIG", "STI", "MISC", "RESP", "EOG", "EMG", "AUX")


def _eeg_names(raw: mne.io.BaseRaw, ecg: str | None = None) -> list[str]:
    cardiac = ecg_channel_names(raw, ecg)
    names = [
        name for name, kind in zip(raw.ch_names, raw.get_channel_types())
        if name not in cardiac and kind == "eeg"
        and not any(token in name.upper() for token in _AUXILIARY_TOKENS)
    ]
    if len(names) < 2:
        raise ValueError("Fewer than two EEG channels remain after excluding auxiliary channels.")
    return names


def _ecg_name(raw: mne.io.BaseRaw, requested: str | None) -> str | None:
    if requested is not None:
        if requested not in raw.ch_names:
            raise ValueError(f"ECG channel not found: {requested}")
        return requested
    return next(
        (name for name, kind in zip(raw.ch_names, raw.get_channel_types())
         if kind == "ecg" or "ECG" in name.upper() or "EKG" in name.upper()),
        None,
    )


def _replace(raw: mne.io.BaseRaw, names: list[str], values: np.ndarray) -> mne.io.BaseRaw:
    output = raw.copy().load_data()
    output._data[[output.ch_names.index(name) for name in names]] = values
    return output


def _apply_ga_aas(
    data: np.ndarray, fs: float, tr_sec: float, start: int, stop: int,
) -> tuple[np.ndarray, dict[str, object]]:
    """Subtract volume-locked templates inside the selected fMRI interval."""
    period = tr_to_samples(tr_sec, fs)
    cleaned = data.copy()
    cleaned[:, start:stop], diagnostics = subtract_volume_gradient(data[:, start:stop], period, fs)
    coverage = [[start + left, start + right] for left, right in diagnostics["covered_intervals_samples"]]
    transitions = [
        {key: start + sample for key, sample in transition.items()}
        for transition in diagnostics["refined_phase_transitions"]
    ]
    return cleaned, {
        **diagnostics,
        "segmentation": AAS_GRADIENT_SEGMENTATION,
        "reconstruction": AAS_GRADIENT_RECONSTRUCTION,
        "offset": 0,
        "period_samples": period,
        "covered_intervals_samples": coverage,
        "refined_phase_transitions": transitions,
        "covered_start_sample": coverage[0][0] if coverage else None,
        "covered_end_sample": coverage[-1][1] if coverage else None,
    }


def _detect_gradient_interval(data, fs, tr_sec, n_slices, names, calibration_seconds):
    settings = {"calibration_seconds": calibration_seconds, "threshold_sigma": 3.0}
    options = {
        "channel_names": names,
        "min_channels_fraction": 0.05,
        "refractory_ms": 10.0,
        "cluster_tolerance_ms": 12.0,
        "min_cycle_peaks": 3,
    }
    retry_windows = (min(calibration_seconds, 2.0), min(calibration_seconds, 0.25))
    for fallback_seconds in retry_windows:
        try:
            detection = detect_gradient_artifact_start(data, fs, tr_sec, n_slices, **options, **settings)
            return detection, settings
        except NoSustainedGradientError:
            # The first calibration window may already contain active gradients.
            settings = {"calibration_seconds": fallback_seconds, "threshold_sigma": 4.0}
    detection = detect_gradient_artifact_start(data, fs, tr_sec, n_slices, **options, **settings)
    if not detection.t_bold_valid:
        raise NoSustainedGradientError("The short calibration did not yield a valid periodic gradient grid.")
    return detection, settings


def finish_ica(raw_bcg, ica_names, metadata, output, manual_exclude=(),
               auto_ocular=True, auto_muscle=True, *, cardiac_data=None):
    """Fit ICA on the reviewed Raw and save the resulting signal and diagnostics."""
    output = Path(output)
    fs = float(raw_bcg.info["sfreq"])
    raw_clean, ica_info = apply_conventional_ica(
        raw_bcg, picks=ica_names, n_components=None, manual_exclude=manual_exclude,
        method="infomax", fit_l_freq=1.0, random_state=97,
        auto_ocular=auto_ocular, auto_muscle=auto_muscle,
        omit_bad_segments_in_scoring=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, cleaned_signal=raw_clean.get_data(), fs=fs, channel_names=np.asarray(raw_clean.ch_names),
        original_start_sample=metadata["input_crop"]["original_start_sample"],
        original_stop_sample=metadata["input_crop"]["original_stop_sample"],
        **(cardiac_data or {}),
    )
    ica = ica_info["ica"]
    ica.exclude = ica_info["excluded_components"]
    ica_path = output.with_name(f"{output.stem}_ica.fif")
    ica.save(ica_path, overwrite=True, verbose="ERROR")
    metadata = dict(metadata)
    metadata.update({
        "ica_method": ica_info["method"],
        "ica_components": int(ica.n_components_),
        "ica_fit_samples": int(ica.n_samples_),
        "ica_excluded_components": ica_info["excluded_components"],
        "ica_ocular_candidates": ica_info["ocular_candidates"],
        "ica_muscle_candidates": ica_info["muscle_candidates"],
    })
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved AAS_AAS_ICA-cleaned EEG to {output} ({len(raw_clean.ch_names)}, {raw_clean.n_times}).")
    print(f"Saved ICA decomposition to {ica_path}.")
    return raw_clean, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean EEG with GA-AAS, BCG-AAS and ICA artifact rejection.")
    parser.add_argument("--subject", default="sub-001")
    parser.add_argument("--task", default="fmrirestingec")
    parser.add_argument("--eeg-root", type=Path, default=DEFAULT_EEG_ROOT)
    parser.add_argument("--fmri-root", type=Path, default=DEFAULT_FMRI_ROOT)
    parser.add_argument("--preprocessing-root", type=Path, default=Path("data/preprocessing"))
    parser.add_argument("--dataset-name", default="Dataset1")
    parser.add_argument("--output", type=Path, help="Optional explicit output path.")
    parser.add_argument("--save-intermediate", action="store_true", help="Save EEG after gradient AAS, filtering, and BCG AAS.")
    parser.add_argument("--use-fmri-checkpoint", action="store_true", help="Detect T0/Tf from GA morphology; disabled by default.")
    parser.add_argument("--calibration-seconds", type=float, default=5.0)
    parser.add_argument("--crop-start-seconds", type=float)
    parser.add_argument("--crop-duration-seconds", type=float)
    parser.add_argument("--ecg-channel")
    parser.add_argument("--skip-bcg", action="store_true")
    parser.add_argument("--ica-exclude", type=int, nargs="*", default=(), help="ICA component indices to exclude.")
    parser.add_argument("--no-auto-ocular-ica", action="store_false", dest="auto_ocular_ica",
                        help="Keep ocular ICA candidates instead of removing them automatically.")
    parser.add_argument("--no-auto-muscle-ica", action="store_false", dest="auto_muscle_ica",
                        help="Keep muscle ICA candidates instead of removing them automatically.")
    parser.add_argument("--stop-before-ica", action="store_true", help="Save AAS stages and quality diagnostics for manual review.")
    args = parser.parse_args()

    eeg_path = args.eeg_root / args.subject / "eeg" / f"{args.subject}_task-{args.task}_eeg.set"
    if not eeg_path.is_file():
        raise FileNotFoundError(f"EEGLAB header not found: {eeg_path}")
    raw = read_raw_eeglab(eeg_path, preload=True, verbose="ERROR")
    raw, crop_info = crop_mne_raw(raw, args.crop_start_seconds, args.crop_duration_seconds)
    acquisition = load_subject_fmri_acquisition(args.fmri_root, args.subject)
    tr_sec, n_slices = float(acquisition["tr_sec"]), int(acquisition["n_slices"])
    ecg = _ecg_name(raw, args.ecg_channel)
    names, fs = _eeg_names(raw, ecg), float(raw.info["sfreq"])
    output = args.output or preprocessing_output_path(args.preprocessing_root, args.dataset_name, "AAS_AAS_ICA", args.subject, args.task)
    metadata_path = output.with_suffix(".json")
    if args.save_intermediate or args.stop_before_ica:
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.unlink(missing_ok=True)
    data = raw.get_data(picks=names)
    start, stop = 0, data.shape[1]
    gradient_sync_settings = None
    if args.use_fmri_checkpoint:
        detection, gradient_sync_settings = _detect_gradient_interval(
            data, fs, tr_sec, n_slices, names, args.calibration_seconds,
        )
        start, stop = detection.t_ga_sample, detection.t_ga_end_sample
    ga_clean, ga_info = _apply_ga_aas(data, fs, tr_sec, start, stop)
    raw_ga = _replace(raw, names, ga_clean)
    if args.save_intermediate or args.stop_before_ica:
        np.savez_compressed(
            output.with_name(f"{output.stem}_after_gradient_aas.npz"),
            cleaned_signal=raw_ga.get_data(), fs=fs, channel_names=np.asarray(raw_ga.ch_names),
            original_start_sample=crop_info["original_start_sample"],
        )

    native_ecg, gradient_ecg = prepare_cardiac_tracks(raw, names, tr_sec, ecg_channel=ecg, start=start, stop=stop)
    cardiac_data = cardiac_archive(native_ecg, gradient_ecg)
    trailing = _trailing_zero_samples(raw)
    raw_bcg, notches = _filter_and_resample(
        raw_ga, names, low_hz=1.0, high_hz=70.0, slice_frequency_hz=n_slices / tr_sec,
        downsample_hz=250.0, trailing_zero_samples=trailing, ecg_channel=ecg,
    )
    crop_info = trimmed_input_crop(crop_info, trailing, fs)
    fs = float(raw_bcg.info["sfreq"])
    if args.save_intermediate or args.stop_before_ica:
        np.savez_compressed(
            output.with_name(f"{output.stem}_after_filter.npz"),
            cleaned_signal=raw_bcg.get_data(), fs=fs, channel_names=np.asarray(raw_bcg.ch_names),
            original_start_sample=crop_info["original_start_sample"],
            original_stop_sample=crop_info["original_stop_sample"], **cardiac_data,
        )

    bcg_info: dict[str, object] = {"applied": False, "reason": "disabled" if args.skip_bcg else "no ECG channel"}
    if not args.skip_bcg and ecg is not None:
        try:
            event_samples = cardiac_event_samples(gradient_ecg, raw_bcg, ecg)
            baseline_sec = (-0.2, -0.1)
            taper_sec = 0.05
            corrected, details = apply_event_locked_aas(
                raw_bcg.get_data(picks=names), event_samples, fs,
                baseline_sec=baseline_sec, taper_sec=taper_sec,
            )
            raw_bcg = _replace(raw_bcg, names, corrected)
            bcg_info = {
                "applied": True,
                "ecg_channel": ecg,
                "n_events": int(len(details["event_samples"])),
                "template_window": details["template_window"],
                "baseline_sec": baseline_sec,
                "taper_sec": taper_sec,
            }
        except (RuntimeError, ValueError) as error:
            warnings.warn(f"BCG AAS was skipped: {error}", RuntimeWarning, stacklevel=2)
            bcg_info = {"applied": False, "ecg_channel": ecg, "reason": str(error)}
    bcg_info["reconstruction"] = AAS_BCG_RECONSTRUCTION

    if args.save_intermediate or args.stop_before_ica:
        np.savez_compressed(
            output.with_name(f"{output.stem}_after_bcg_aas.npz"),
            cleaned_signal=raw_bcg.get_data(),
            fs=fs,
            channel_names=np.asarray(raw_bcg.ch_names),
            original_start_sample=crop_info["original_start_sample"],
            original_stop_sample=crop_info["original_stop_sample"], **cardiac_data,
        )

    ica_names, quality = assess_ica_input(raw_bcg, names)
    metadata = {
        "channel_nomenclature": EEG_CHANNEL_NOMENCLATURE,
        "ecg_preserved": True,
        "ecg_gradient_reference": True,
        "notch_frequencies_hz": notches,
        "downsample_hz": fs,
        "gradient_fs": float(raw.info["sfreq"]),
        "tr_sec": tr_sec, "n_slices": n_slices, "slice_period_sec": tr_sec / n_slices,
        "use_fmri_checkpoint": args.use_fmri_checkpoint, "fmri_start_sample": start, "fmri_end_sample": stop,
        "gradient_sync_settings": gradient_sync_settings,
        "input_crop": crop_info,
        "ga_aas": ga_info, "bcg_aas": bcg_info,
        "eeg_quality": quality,
    }
    if args.stop_before_ica:
        review_path = output.with_name(f"{output.stem}_before_ica.json")
        review_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Saved pre-ICA review diagnostics to {review_path}.")
        return
    finish_ica(
        raw_bcg, ica_names, metadata, output, args.ica_exclude,
        args.auto_ocular_ica, args.auto_muscle_ica, cardiac_data=cardiac_data,
    )


if __name__ == "__main__":
    main()
