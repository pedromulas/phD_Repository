"""Consistent output locations for named EEG preprocessing strategies."""

from __future__ import annotations

import json
from pathlib import Path

AAS_GRADIENT_SEGMENTATION = "volume"
AAS_GRADIENT_RECONSTRUCTION = "original_sample_grid_refined_transitions"
AAS_BCG_RECONSTRUCTION = "baseline_centered_tapered"
EEG_CHANNEL_NOMENCLATURE = "egi32_verified_1020"
AAS_ICA_QUALITY_VERSION = 1


def has_current_aas_aas_ica(output: Path) -> bool:
    """Identify results generated with the current AAS_AAS_ICA stages."""
    try:
        metadata = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
        gradient = metadata["ga_aas"]
        return (
            gradient["segmentation"] == AAS_GRADIENT_SEGMENTATION
            and gradient["reconstruction"] == AAS_GRADIENT_RECONSTRUCTION
            and metadata["bcg_aas"]["reconstruction"] == AAS_BCG_RECONSTRUCTION
            and metadata.get("channel_nomenclature") == EEG_CHANNEL_NOMENCLATURE
            and metadata.get("ica_method") == "infomax"
            and metadata.get("ecg_gradient_reference") is True
            and metadata.get("eeg_quality", {}).get("version") == AAS_ICA_QUALITY_VERSION
            and output.with_name(f"{output.stem}_ica.fif").is_file()
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False


def subject_output_name(subject: str) -> str:
    """Convert BIDS ``sub-001`` to the requested ``subject001`` label."""
    value = str(subject).strip()
    if value.lower().startswith("sub-"):
        value = value[4:]
    elif value.lower().startswith("subject"):
        value = value[7:]
    digits = "".join(character for character in value if character.isdigit())
    return f"subject{digits}" if digits else f"subject{value.lower()}"


def recording_output_name(task: str) -> str:
    """Create a compact recording label, e.g. ``fmrirestingec`` -> ``restingec``."""
    value = str(task).strip().lower().replace("-", "").replace("_", "")
    if value.startswith("fmri"):
        value = value[4:]
    if value.startswith("task"):
        value = value[4:]
    return value or "recording"


def preprocessing_output_path(
    preprocessing_root: Path,
    dataset_name: str,
    algorithm_name: str,
    subject: str,
    task: str,
) -> Path:
    """Return the standard ``.npz`` result path for one preprocessing run."""
    filename = f"{subject_output_name(subject)}_{recording_output_name(task)}.npz"
    return Path(preprocessing_root) / dataset_name / algorithm_name / filename
