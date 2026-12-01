"""Verified 10–20 aliases for Dataset1's 32-channel EGI layout."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import mne
import numpy as np


# Gallego-Rudolf, https://www.researchgate.net/post/Which-strategies-can-we-use-to-attenuate-the-BCG-artifact-in-the-frontal-and-central-electrodes-and-homogenize-the-distribution-of-the-BCG-amplitude
EGI32_TO_1020 = {
    "E1": "Fp1", "E2": "Fp2", "E3": "F3", "E4": "F4",
    "E5": "C3", "E6": "C4", "E7": "P3", "E8": "P4",
    "E9": "O1", "E10": "O2", "E11": "F7", "E12": "F8",
    "E13": "T3", "E14": "T4", "E15": "T5", "E16": "T6",
    "E17": "Fz", "E19": "Pz",
}
_NATIVE_NAMES = {f"E{index}" for index in range(1, 33)}

# Head-frame positions in metres from Dataset1's EEGLAB template.
_MONTAGE_ANCHORS = {
    "E1": (-0.0270, 0.0888, 0.0109),
    "E2": (0.0270, 0.0888, 0.0109),
    "E17": (0.0, 0.0796, 0.0504),
    "E18": (0.0, 0.0927, -0.0221),
}


def egi32_channel_labels(names: Sequence[str]) -> list[str]:
    """Translate complete legacy Dataset1 archives, which store labels only."""
    if not _NATIVE_NAMES.issubset(names):
        return list(names)
    aliases = [EGI32_TO_1020.get(name, name) for name in names]
    if len(set(aliases)) != len(aliases):
        raise ValueError("EGI32 channel aliases would create duplicate channel names.")
    return aliases


def read_raw_eeglab(*args, **kwargs) -> mne.io.BaseRaw:
    """Load an EEGLAB recording and rename electrodes on the verified montage."""
    raw = mne.io.read_raw_eeglab(*args, **kwargs)
    if not _NATIVE_NAMES.issubset(raw.ch_names):
        return raw
    montage = raw.get_montage()
    if montage is None:
        return raw
    positions = montage.get_positions()
    if positions["coord_frame"] == "head" and all(
        np.linalg.norm(positions["ch_pos"].get(name, np.full(3, np.nan)) - expected) <= 0.002
        for name, expected in _MONTAGE_ANCHORS.items()
    ):
        names = egi32_channel_labels(raw.ch_names)
        raw.rename_channels({old: new for old, new in zip(raw.ch_names, names) if old != new})
    return raw


def ecg_channel_names(raw: mne.io.BaseRaw, explicit: str | None = None) -> list[str]:
    """Find cardiac references by their declared type, label, or explicit selection."""
    if explicit is not None and explicit not in raw.ch_names:
        raise ValueError(f"ECG channel not found: {explicit}")
    return [
        name for name, kind in zip(raw.ch_names, raw.get_channel_types(), strict=True)
        if name == explicit or kind == "ecg" or "ECG" in name.upper() or "EKG" in name.upper()
    ]


def result_has_channel_labels(
    output: Path, expected: Sequence[str], *, native_ecg_names: Sequence[str] = (),
) -> bool:
    """Check whether cached results already use the input recording's labels."""
    try:
        with np.load(output, allow_pickle=False) as archive:
            names = archive["channel_names"].tolist()
            if native_ecg_names:
                if not {"ecg_signal", "ecg_ga_corrected", "ecg_fs", "ecg_first_samp", "ecg_channel_names"}.issubset(archive.files):
                    return False
                stored_ecg = archive["ecg_channel_names"].tolist()
                if set(stored_ecg) != set(native_ecg_names):
                    return False
                names.extend(name for name in stored_ecg if name not in names)
        return len(names) == len(expected) and set(names) == set(expected)
    except (KeyError, OSError, TypeError, ValueError):
        return False
