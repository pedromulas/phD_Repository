"""Apply a trained BCGGAN checkpoint to contaminated EEG without clean data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .eeg_channel_names import ecg_channel_names, read_raw_eeglab
else:  # Direct script execution
    from eeg_channel_names import ecg_channel_names, read_raw_eeglab

try:  # Supports both ``python -m functions...`` and direct script execution.
    from functions.bcggan import BCGGANTrainer
    from functions.preprocessing_window import crop_mne_raw
except ModuleNotFoundError:  # pragma: no cover - direct execution convenience
    from bcggan import BCGGANTrainer
    from preprocessing_window import crop_mne_raw


_AUXILIARY_TOKENS = ("ECG", "EKG", "VREF", "TRIG", "STI", "MISC", "RESP", "EOG", "EMG", "AUX")


def apply_checkpoint(
    checkpoint: Path,
    corrupted_set: Path,
    output: Path,
    window_s: float = 5.0,
    stride_s: float = 5.0,
    batch_size: int = 32,
    crop_start_seconds: float | None = None,
    crop_duration_seconds: float | None = None,
) -> dict[str, object]:
    """Load only contaminated EEG, clean it, and save a portable NumPy result."""
    raw = read_raw_eeglab(corrupted_set, preload=True, verbose="ERROR")
    raw, crop_info = crop_mne_raw(raw, crop_start_seconds, crop_duration_seconds)
    corrupted = raw.get_data()
    trainer = BCGGANTrainer.load_checkpoint(checkpoint)
    cardiac = ecg_channel_names(raw)
    cardiac_indices = [raw.ch_names.index(name) for name in cardiac]
    eeg_indices = [
        index for index, name in enumerate(raw.ch_names)
        if name not in cardiac and not any(token in name.upper() for token in _AUXILIARY_TOKENS)
    ]
    cleaned = corrupted.copy()
    if trainer.config.channels in (1, len(eeg_indices)):
        cleaned[eeg_indices] = trainer.clean_recording(corrupted[eeg_indices], float(raw.info["sfreq"]), window_s, stride_s, batch_size)
    else:
        # Legacy checkpoints can require a slot for every recorded channel.
        model_input = corrupted.copy()
        model_input[cardiac_indices] = 0
        cleaned = trainer.clean_recording(model_input, float(raw.info["sfreq"]), window_s, stride_s, batch_size)
        cleaned[cardiac_indices] = corrupted[cardiac_indices]
    output.parent.mkdir(parents=True, exist_ok=True)
    result: dict[str, object] = {
        "cleaned_signal": cleaned,
        "corrupted_signal": corrupted,
        "fs": float(raw.info["sfreq"]),
        "channel_names": np.asarray(raw.ch_names),
        "crop_start_sec": float(crop_info["start_sec"]),
        "crop_stop_sec": float(crop_info["stop_sec"]),
    }
    np.savez_compressed(output, **result)
    # TODO: add test-set quality metrics once the project selects their definitions.
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean contaminated test EEG using a trained BCGGAN checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corrupted-set", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-seconds", type=float, default=5.0, help="Must match the 5-second windows used during training.")
    parser.add_argument("--stride-seconds", type=float, default=5.0, help="Use 5 seconds to concatenate non-overlapping model outputs.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--crop-start-seconds", type=float)
    parser.add_argument("--crop-duration-seconds", type=float)
    args = parser.parse_args()
    result = apply_checkpoint(
        args.checkpoint, args.corrupted_set, args.output,
        args.window_seconds, args.stride_seconds, args.batch_size,
        args.crop_start_seconds, args.crop_duration_seconds,
    )
    print(f"Saved cleaned EEG to {args.output} ({result['cleaned_signal'].shape}).")


if __name__ == "__main__":
    main()
