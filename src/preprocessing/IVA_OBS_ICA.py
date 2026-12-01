"""IVA for GA, cardiac OBS for BCG, and Infomax ICA for ocular/muscle artefacts."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from fractions import Fraction
from pathlib import Path

import mne
import numpy as np
from scipy.signal import resample_poly

try:
    from functions.aas_ga import subtract_volume_gradient, tr_to_samples
    from functions.eeg_channel_names import ecg_channel_names, read_raw_eeglab
    from functions.eeg_preprocessing import (
        _filter_and_resample, _trailing_zero_samples, cardiac_archive, cardiac_event_samples,
        prepare_cardiac_tracks, trimmed_input_crop,
    )
    from functions.appear_utils import apply_event_locked_obs, load_subject_fmri_acquisition
    from functions.bcg_alignment import bcg_comparison_metrics
    from functions.gradient_sync import detect_gradient_artifact_start
    from functions.ica_conventional import apply_conventional_ica
    from functions.iva_ga import apply_iva_ga_to_raw
    from functions.preprocessing_paths import preprocessing_output_path
    from functions.preprocessing_window import crop_mne_raw
except ModuleNotFoundError:  # pragma: no cover - direct execution convenience
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from functions.aas_ga import subtract_volume_gradient, tr_to_samples
    from functions.eeg_channel_names import ecg_channel_names, read_raw_eeglab
    from functions.eeg_preprocessing import (
        _filter_and_resample, _trailing_zero_samples, cardiac_archive, cardiac_event_samples,
        prepare_cardiac_tracks, trimmed_input_crop,
    )
    from functions.appear_utils import apply_event_locked_obs, load_subject_fmri_acquisition
    from functions.bcg_alignment import bcg_comparison_metrics
    from functions.gradient_sync import detect_gradient_artifact_start
    from functions.ica_conventional import apply_conventional_ica
    from functions.iva_ga import apply_iva_ga_to_raw
    from functions.preprocessing_paths import preprocessing_output_path
    from functions.preprocessing_window import crop_mne_raw


DEFAULT_EEG_ROOT = Path("data/raw/Dataset1/Simultaneous_EEG_fMRI/BIDS_dataset_EEG")
DEFAULT_FMRI_ROOT = Path("data/raw/Dataset1/Simultaneous_EEG_fMRI/BIDS_dataset_MRI")
_AUXILIARY_TOKENS = ("ECG", "EKG", "VREF", "TRIG", "STI", "MISC", "RESP", "EOG", "EMG", "AUX")


def _eeg_names(raw: mne.io.BaseRaw, ecg: str | None = None) -> list[str]:
    cardiac = ecg_channel_names(raw, ecg)
    names = [name for name in raw.ch_names if name not in cardiac and not any(token in name.upper() for token in _AUXILIARY_TOKENS)]
    if len(names) < 2:
        raise ValueError("Fewer than two EEG channels remain after excluding auxiliary channels.")
    return names


def _replace(raw: mne.io.BaseRaw, names: list[str], values: np.ndarray) -> mne.io.BaseRaw:
    output = raw.copy().load_data()
    output._data[[output.ch_names.index(name) for name in names]] = values
    return output


def _resample_to(data: np.ndarray, source_fs: float, target_fs: float, target_samples: int) -> np.ndarray:
    """Resample channels x samples and preserve the requested output length."""
    ratio = Fraction(target_fs / source_fs).limit_denominator(10_000)
    resampled = resample_poly(data, ratio.numerator, ratio.denominator, axis=-1)
    if resampled.shape[1] >= target_samples:
        return resampled[:, :target_samples]
    padded = np.zeros((resampled.shape[0], target_samples), dtype=resampled.dtype)
    padded[:, : resampled.shape[1]] = resampled
    return padded


def _reconstruct_iva_gradient(
    original: np.ndarray, iva_correction: np.ndarray, *, fs: float, iva_fs: float, tr_sec: float,
) -> tuple[np.ndarray, dict[str, int | float]]:
    """Blend supported IVA corrections into a continuous volume-template reconstruction."""
    period = tr_to_samples(tr_sec, fs)
    iva_period = tr_to_samples(tr_sec, iva_fs)
    iva_volumes = iva_correction.shape[1] // iva_period
    usable = iva_volumes * iva_period
    iva_epochs = iva_correction[:, :usable].reshape(original.shape[0], iva_volumes, iva_period)
    iva_epochs -= iva_epochs.mean(axis=-1, keepdims=True)
    iva_correction[:, usable:] = 0

    reference, diagnostics = subtract_volume_gradient(original, period, fs, refine_onset=True)
    template = original - reference
    if not np.isclose(iva_fs, fs):
        correction_length = original.shape[1]
        # IVA only estimates the artefact in its working band. The volume
        # template supplies the complementary correction at the native rate.
        lowered = _resample_to(template, fs, iva_fs, iva_correction.shape[1])
        template = _resample_to(lowered, iva_fs, fs, correction_length)
        iva_correction = _resample_to(iva_correction, iva_fs, fs, correction_length)

    taper = min(max(2, round(0.02 * fs)), (period - 1) // 2)
    blend = np.ones(period)
    if taper:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, taper))
        blend[:taper], blend[-taper:] = ramp, ramp[::-1]
    blend_sum = blend.sum()
    iva_stop = min(original.shape[1], round(usable / iva_fs * fs))
    accepted_count = 0
    accepted_weight = 0.0
    for start, stop in diagnostics["covered_intervals_samples"]:
        first_volume = (start + period - 1) // period
        last_volume = min(stop, iva_stop) // period
        for volume in range(first_volume, last_volume):
            samples = slice(volume * period, (volume + 1) * period)
            before = reference[:, samples]
            expected = template[:, samples]
            extra = iva_correction[:, samples] - expected
            # Center the tapered addition so that IVA does not change the baseline.
            extra -= (extra @ blend / blend_sum)[:, None]
            extra *= blend
            before_diff = np.diff(before, axis=-1)
            extra_diff = np.diff(extra, axis=-1)
            template_diff = np.diff(expected, axis=-1)
            # Limit the blend by the best gain for each criterion, so it cannot
            # increase residual energy or overshoot the scanner-aligned residual.
            extra_energy = np.sum(extra_diff**2, axis=-1)
            energy_gain = np.divide(
                np.sum(before_diff * extra_diff, axis=-1), extra_energy,
                out=np.zeros_like(extra_energy), where=extra_energy > 0,
            )
            extra_gradient = np.sum(extra_diff * template_diff, axis=-1)
            gradient_gain = np.divide(
                np.sum(before_diff * template_diff, axis=-1), extra_gradient,
                out=np.zeros_like(extra_gradient), where=extra_gradient != 0,
            )
            gain = np.clip(np.minimum(energy_gain, gradient_gain), 0, 1)
            accepted = np.isfinite(gain) & (gain > 0)
            before[accepted] -= gain[accepted, None] * extra[accepted]
            accepted_count += int(accepted.sum())
            accepted_weight += float(gain[accepted].sum())

    return reference, {
        "iva_accepted_channel_volumes": accepted_count,
        "iva_mean_blend_weight": accepted_weight / accepted_count if accepted_count else 0.0,
        "gradient_validated_samples": sum(stop - start for start, stop in diagnostics["covered_intervals_samples"]),
        "gradient_tail_samples": diagnostics["tail_samples"],
        "gradient_tail_corrected_samples": diagnostics["tail_corrected_samples"],
    }


def _json_default(value: object) -> object:
    """Convert NumPy scalar/array metadata into standard JSON values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _apply_iva_gradient(
    raw: mne.io.BaseRaw,
    names: list[str],
    *,
    tr_sec: float,
    n_slices: int,
    use_fmri_checkpoint: bool = False,
    calibration_seconds: float = 5.0,
    iva_sfreq: float = 250.0,
    iva_epochs_per_block: int = 40,
    iva_overlap_epochs: int = 4,
    iva_g_max_iter: int = 100,
    iva_l_max_iter: int = 200,
    iva_backend: str = "auto",
    iva_gpu_learning_rate: float = 1e-2,
) -> tuple[mne.io.BaseRaw, dict[str, object]]:
    """Fit IVA on complete TR epochs and return the EEG at the input sampling rate."""
    fs = float(raw.info["sfreq"])
    start, stop = 0, int(raw.n_times)
    if use_fmri_checkpoint:
        detection = detect_gradient_artifact_start(
            raw.get_data(picks=names), fs, tr_sec, n_slices,
            calibration_seconds=calibration_seconds,
            channel_names=names,
        )
        start, stop = detection.t_ga_sample, detection.t_ga_end_sample

    # IVA is fitted to complete TR epochs. With a checkpoint, only the fMRI
    # interval is processed and then reinserted into the original recording.
    iva_input = raw.copy().crop(start / fs, (stop - 1) / fs, include_tmax=True) if use_fmri_checkpoint else raw
    iva_fs = fs if iva_sfreq <= 0 or iva_sfreq >= fs else float(iva_sfreq)
    iva_work = iva_input.copy().pick(names)
    if not np.isclose(iva_fs, fs):
        iva_work.resample(iva_fs, npad="auto", verbose="ERROR")
    block_size = None if iva_epochs_per_block <= 0 else iva_epochs_per_block
    gpu_runner = None
    if iva_backend != "cpu":
        try:
            from functions.iva_torch_gpu import cuda_available, run_blockwise_torch_iva_ga
        except (ImportError, OSError) as error:
            if iva_backend == "gpu":
                raise RuntimeError("GPU IVA could not load its PyTorch backend.") from error
        else:
            if cuda_available():
                gpu_runner = run_blockwise_torch_iva_ga
            elif iva_backend == "gpu":
                raise RuntimeError("--iva-backend gpu was requested, but CUDA is not available.")
    print(
        f"IVA configuration: {iva_work.n_times / iva_fs:.1f} s at {iva_fs:g} Hz | "
        f"backend={'gpu' if gpu_runner is not None else 'cpu'} | blocks={block_size or 'global'} TR | "
        f"iterations G/L={iva_g_max_iter}/{iva_l_max_iter}",
        flush=True,
    )
    if gpu_runner is not None:
        if block_size is None:
            raise ValueError("GPU IVA requires --iva-epochs-per-block greater than zero.")
        iva_result = gpu_runner(
            iva_work.get_data(picks=names), TR=tr_sec, fs=iva_fs,
            epochs_per_block=block_size, overlap_epochs=iva_overlap_epochs,
            periodic_frequency_hz=n_slices / tr_sec, max_iter=iva_l_max_iter,
            learning_rate=iva_gpu_learning_rate, random_state=0,
        )
        iva_values = np.asarray(iva_result["cleaned_signal"])
    else:
        iva_clean, iva_result = apply_iva_ga_to_raw(
            iva_work, TR=tr_sec, picks=names, periodic_frequency_hz=n_slices / tr_sec,
            iva_g_max_iter=iva_g_max_iter, iva_l_max_iter=iva_l_max_iter,
            epochs_per_block=block_size, overlap_epochs=iva_overlap_epochs, random_state=0,
        )
        iva_values = iva_clean.get_data(picks=names)
    iva_input_data = iva_work.get_data(picks=names)
    iva_input_data -= iva_values
    corrected, reconstruction = _reconstruct_iva_gradient(
        iva_input.get_data(picks=names), iva_input_data, fs=fs, iva_fs=iva_fs, tr_sec=tr_sec,
    )
    raw_iva = raw.copy().load_data()
    raw_iva._data[[raw_iva.ch_names.index(name) for name in names], start:stop] = corrected
    return raw_iva, {
        "fmri_start_sample": start, "fmri_end_sample": stop,
        "iva_ga_component": int(iva_result["ga_component"]) if "ga_component" in iva_result else None,
        "iva_library": iva_result["library_used"], "iva_sampling_frequency_hz": iva_fs,
        "iva_backend": iva_result.get("backend", "cpu"), "iva_device": iva_result.get("device", "cpu"),
        "iva_epochs_per_block": block_size, "iva_overlap_epochs": iva_overlap_epochs,
        "iva_g_max_iter": iva_g_max_iter, "iva_l_max_iter": iva_l_max_iter,
        "iva_gpu_learning_rate": iva_gpu_learning_rate,
        "iva_blocks": iva_result.get("blocks"),
        **reconstruction,
    }


def _apply_obs_bcg(
    raw_iva: mne.io.BaseRaw,
    names: list[str],
    *,
    ecg_channel: str | None = None,
    skip_bcg: bool = False,
    obs_components: int = 4,
    cardiac_reference: mne.io.BaseRaw | None = None,
    align_events: bool = False,
    compare_modes: bool = False,
) -> tuple[mne.io.BaseRaw, dict[str, object]]:
    """Apply heartbeat-locked OBS and keep the auxiliary channels available."""
    fs = float(raw_iva.info["sfreq"])
    reference = raw_iva if cardiac_reference is None else cardiac_reference
    cardiac = ecg_channel_names(reference, ecg_channel)
    ecg_name = ecg_channel or next(iter(cardiac), None)
    obs_info: dict[str, object] = {"applied": False, "reason": "disabled" if skip_bcg else "no ECG channel"}
    raw_obs = raw_iva.copy().load_data()
    if not skip_bcg and ecg_name is not None:
        try:
            native_samples = cardiac_event_samples(reference, reference, ecg_name)
            event_times = native_samples / float(reference.info["sfreq"])
            obs_info["event_times_sec"] = event_times.tolist()
            event_samples = np.rint(event_times * fs).astype(int)
            baseline_sec = (-0.2, -0.1)
            taper_sec = 0.05
            data = raw_iva.get_data(picks=names)
            settings = dict(
                n_components=obs_components, baseline_sec=baseline_sec, taper_sec=taper_sec, robust_neighbors=True,
            )
            corrected, details = apply_event_locked_obs(
                data, event_samples, fs, **settings, align_events=align_events,
            )
            raw_obs = _replace(raw_obs, names, corrected)
            obs_info.update({
                "applied": True, "ecg_channel": ecg_name, "n_events": int(len(details["event_samples"])),
                "n_components": obs_components, "baseline_sec": baseline_sec, "taper_sec": taper_sec,
                "robust_neighbors": True,
                "alignment_mode": "adaptive" if align_events else "r_peak",
                "alignment_shifts_ms": ((details["aligned_event_samples"] - details["event_samples"]) * (1000 / fs)).tolist(),
                "bcg_peak_times_sec": (details["bcg_peak_samples"] / fs).tolist(),
            })
            obs_info.pop("reason", None)
        except (RuntimeError, ValueError) as error:
            warnings.warn(f"BCG OBS was skipped: {error}", RuntimeWarning, stacklevel=2)
            obs_info.update(applied=False, ecg_channel=ecg_name, reason=str(error))
    if compare_modes and obs_info["applied"]:
        alternative, _ = apply_event_locked_obs(data, event_samples, fs, **settings, align_events=not align_events)
        ecg = reference.get_data(picks=[ecg_name])[0]
        posterior = [i for i, name in enumerate(names) if name.upper().startswith(("P", "O"))]
        conventional, adaptive = (alternative, corrected) if align_events else (corrected, alternative)
        obs_info["comparison"] = {
            label: bcg_comparison_metrics(values, ecg, fs, float(reference.info["sfreq"]), details["event_samples"], posterior)
            for label, values in (("before_obs", data), ("r_peak", conventional), ("adaptive", adaptive))
        }
    return raw_obs, obs_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean EEG with IVA-GA, OBS-BCG and ICA ocular/muscle rejection.")
    parser.add_argument("--subject", default="sub-001")
    parser.add_argument("--task", default="fmrirestingec")
    parser.add_argument("--eeg-root", type=Path, default=DEFAULT_EEG_ROOT)
    parser.add_argument("--fmri-root", type=Path, default=DEFAULT_FMRI_ROOT)
    parser.add_argument("--preprocessing-root", type=Path, default=Path("data/preprocessing"))
    parser.add_argument("--dataset-name", default="Dataset1")
    parser.add_argument("--output", type=Path, help="Optional explicit output path.")
    parser.add_argument("--use-fmri-checkpoint", action="store_true", help="Apply IVA only inside automatically detected T0/Tf; disabled by default.")
    parser.add_argument("--calibration-seconds", type=float, default=5.0)
    parser.add_argument("--crop-start-seconds", type=float)
    parser.add_argument("--crop-duration-seconds", type=float)
    parser.add_argument("--ecg-channel")
    parser.add_argument("--skip-bcg", action="store_true")
    parser.add_argument("--obs-components", type=int, default=4)
    parser.add_argument("--obs-align-bcg", action="store_true", help="Align OBS windows to a local multichannel BCG template.")
    parser.add_argument("--obs-compare", action="store_true", help="Measure both OBS modes on the same EEG before ICA.")
    parser.add_argument("--iva-sfreq", type=float, default=250.0, help="Sampling frequency used only while fitting IVA; use 0 to preserve the original rate.")
    parser.add_argument("--iva-epochs-per-block", type=int, default=40, help="Complete TR epochs per IVA block; use 0 for one global IVA fit.")
    parser.add_argument("--iva-overlap-epochs", type=int, default=4, help="TR-epoch overlap between IVA blocks.")
    parser.add_argument("--iva-g-max-iter", type=int, default=100)
    parser.add_argument("--iva-l-max-iter", type=int, default=200)
    parser.add_argument("--iva-backend", choices=("auto", "cpu", "gpu"), default="auto", help="Use CUDA IVA when available; 'cpu' uses the reference library.")
    parser.add_argument("--iva-gpu-learning-rate", type=float, default=1e-2)
    parser.add_argument("--ica-exclude", type=int, nargs="*", default=())
    parser.add_argument("--no-auto-ocular-ica", action="store_false", dest="auto_ocular_ica", default=True,
                        help="Keep ocular ICA candidates instead of removing them automatically.")
    parser.add_argument("--no-auto-muscle-ica", action="store_false", dest="auto_muscle_ica", default=True,
                        help="Keep muscle ICA candidates instead of removing them automatically.")
    args = parser.parse_args()

    eeg_path = args.eeg_root / args.subject / "eeg" / f"{args.subject}_task-{args.task}_eeg.set"
    if not eeg_path.is_file():
        raise FileNotFoundError(f"EEGLAB header not found: {eeg_path}")
    raw = read_raw_eeglab(eeg_path, preload=True, verbose="ERROR")
    raw, crop_info = crop_mne_raw(raw, args.crop_start_seconds, args.crop_duration_seconds)
    names = _eeg_names(raw, args.ecg_channel)
    acquisition = load_subject_fmri_acquisition(args.fmri_root, args.subject)
    tr_sec, n_slices = float(acquisition["tr_sec"]), int(acquisition["n_slices"])
    raw_iva, iva_info = _apply_iva_gradient(
        raw, names, tr_sec=tr_sec, n_slices=n_slices,
        use_fmri_checkpoint=args.use_fmri_checkpoint, calibration_seconds=args.calibration_seconds,
        iva_sfreq=args.iva_sfreq, iva_epochs_per_block=args.iva_epochs_per_block,
        iva_overlap_epochs=args.iva_overlap_epochs, iva_g_max_iter=args.iva_g_max_iter,
        iva_l_max_iter=args.iva_l_max_iter, iva_backend=args.iva_backend,
        iva_gpu_learning_rate=args.iva_gpu_learning_rate,
    )
    native_ecg, gradient_ecg = prepare_cardiac_tracks(
        raw, names, tr_sec, ecg_channel=args.ecg_channel,
        start=iva_info["fmri_start_sample"], stop=iva_info["fmri_end_sample"],
    )
    trailing = _trailing_zero_samples(raw)
    raw_filtered, notches = _filter_and_resample(
        raw_iva, names, low_hz=1.0, high_hz=70.0, slice_frequency_hz=n_slices / tr_sec,
        downsample_hz=250.0, trailing_zero_samples=trailing, ecg_channel=args.ecg_channel,
    )
    crop_info = trimmed_input_crop(crop_info, trailing, float(raw.info["sfreq"]))
    raw_obs, obs_info = _apply_obs_bcg(
        raw_filtered, names, ecg_channel=args.ecg_channel, skip_bcg=args.skip_bcg,
        obs_components=args.obs_components, cardiac_reference=gradient_ecg,
        align_events=args.obs_align_bcg, compare_modes=args.obs_compare,
    )

    raw_clean, ica_result = apply_conventional_ica(
        raw_obs, picks=names, n_components=None, manual_exclude=args.ica_exclude,
        method="infomax", auto_ocular=args.auto_ocular_ica, auto_muscle=args.auto_muscle_ica,
        fit_l_freq=1.0, random_state=97,
    )
    output = args.output or preprocessing_output_path(args.preprocessing_root, args.dataset_name, "IVA_OBS_ICA", args.subject, args.task)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, cleaned_signal=raw_clean.get_data(), fs=float(raw_clean.info["sfreq"]),
        channel_names=np.asarray(raw_clean.ch_names), **cardiac_archive(native_ecg, gradient_ecg),
    )
    ica_path = output.with_name(f"{output.stem}_ica.fif")
    ica_result["ica"].save(ica_path, overwrite=True)
    np.savez_compressed(
        output.with_name(f"{output.stem}_ica_analysis.npz"),
        channel_names=np.asarray(ica_result["picks"]),
        topographies=np.asarray(ica_result["ica"].get_components()),
        excluded_components=np.asarray(ica_result["excluded_components"], dtype=int),
        ocular_candidates=np.asarray(ica_result["ocular_candidates"], dtype=int),
        muscle_candidates=np.asarray(ica_result["muscle_candidates"], dtype=int),
    )
    metadata = {
        "tr_sec": tr_sec, "n_slices": n_slices, "use_fmri_checkpoint": args.use_fmri_checkpoint,
        "input_crop": crop_info,
        "ecg_gradient_reference": True,
        "notch_frequencies_hz": notches,
        "downsample_hz": float(raw_clean.info["sfreq"]),
        **iva_info,
        "obs_bcg": obs_info, "ica_excluded_components": ica_result["excluded_components"],
        "ica_ocular_candidates": ica_result["ocular_candidates"], "ica_muscle_candidates": ica_result["muscle_candidates"],
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, default=_json_default), encoding="utf-8")
    print(f"Saved IVA_OBS_ICA-cleaned EEG to {output} ({raw_clean.get_data().shape}).")
    print(f"Saved ICA decomposition to {ica_path}.")


if __name__ == "__main__":
    main()
