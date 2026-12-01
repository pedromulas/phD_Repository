"""Align and display original and processed EEG in separate MNE browsers."""

import json
from pathlib import Path

import mne
import numpy as np
from scipy.signal import welch

from .eeg_channel_names import ecg_channel_names, egi32_channel_labels


def load_gradient_corrected_ecg(output: Path) -> mne.io.RawArray | None:
    """Load the gradient-corrected cardiac track on its native sample grid."""
    with np.load(output, allow_pickle=False) as archive:
        if "ecg_ga_corrected" not in archive:
            return None
        info = mne.create_info(archive["ecg_channel_names"].tolist(), float(archive["ecg_fs"]), ch_types="ecg")
        return mne.io.RawArray(
            archive["ecg_ga_corrected"], info, first_samp=int(archive["ecg_first_samp"]), verbose="ERROR",
        )


def add_gradient_corrected_ecg_spectrum(
    ax, ecg: mne.io.BaseRaw | None, *, start_sec: float, stop_sec: float, fmax_hz: float,
    ecg_channel: str | None = None,
) -> bool:
    """Overlay the corrected ECG spectrum at its native sampling rate."""
    if ecg is None:
        return False
    names = ecg_channel_names(ecg, ecg_channel)
    name = ecg_channel or next(iter(names), None)
    if name is None:
        return False

    fs = float(ecg.info["sfreq"])
    start = max(0, round(start_sec * fs))
    stop = min(ecg.n_times, round(stop_sec * fs))
    if stop - start < 2:
        return False

    volts = ecg.get_data(picks=[name], start=start, stop=stop)[0]
    frequencies, power = welch(volts * 1e6, fs=fs, nperseg=min(round(4 * fs), volts.size))
    band = frequencies <= min(fmax_hz, fs / 2)
    ax.plot(
        frequencies[band], power[band], color="#e00000", linewidth=2.4,
        zorder=10, label=f"ECG tras corrección de gradiente ({name})",
    )
    return True


def load_eeg_comparison(
    raw: mne.io.BaseRaw,
    output: Path,
    display_channels: list[str],
) -> tuple[mne.io.BaseRaw, mne.io.RawArray]:
    """Return original and processed traces over the same channels and samples."""
    metadata_path = output.with_suffix(".json")
    metadata = {}
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    with np.load(output, allow_pickle=False) as archive:
        signal = archive["cleaned_signal"]
        fs = float(archive["fs"])
        channels = archive["channel_names"].tolist()
        start_sample = int(archive["original_start_sample"]) if "original_start_sample" in archive else None
        stop_sample = int(archive["original_stop_sample"]) if "original_stop_sample" in archive else None
        crop_start_sec = float(archive["crop_start_sec"]) if "crop_start_sec" in archive else None
        stored_ecg = archive["ecg_channel_names"].tolist() if "ecg_channel_names" in archive else []

    raw_fs = float(raw.info["sfreq"])
    same_rate = np.isclose(fs, raw_fs, rtol=0, atol=1e-9)
    cardiac = set(ecg_channel_names(raw)) | set(stored_ecg)
    if set(channels) != set(raw.ch_names):
        channels = egi32_channel_labels(channels)
    if len(channels) != len(set(channels)) or set(channels) - set(raw.ch_names) or set(channels) - cardiac != set(raw.ch_names) - cardiac:
        raise ValueError("Los canales del EEG original y procesado difieren.")
    if signal.ndim != 2 or signal.shape[0] != len(channels) or not signal.shape[1]:
        raise ValueError("El resultado debe contener una fila por canal y al menos una muestra.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("La frecuencia de muestreo del EEG procesado no es válida.")

    crop = metadata.get("input_crop", {})
    if "original_start_sample" in crop:
        offset = int(crop["original_start_sample"])
    elif start_sample is not None:
        offset = start_sample
    elif crop_start_sec is not None:
        offset = round(crop_start_sec * raw_fs)
    elif signal.shape[1] == round(raw.n_times * fs / raw_fs):
        offset = 0
    else:
        raise ValueError("Faltan los metadatos del recorte para alinear el resultado.")

    stop = offset + round(signal.shape[1] * raw_fs / fs)
    if not same_rate and "original_stop_sample" in crop:
        stop = int(crop["original_stop_sample"])
    elif not same_rate and stop_sample is not None:
        stop = stop_sample
    if not 0 <= offset < stop <= raw.n_times:
        raise ValueError("El tramo procesado queda fuera del registro original.")

    display_channels = [name for name in display_channels if same_rate or name not in cardiac]
    if not display_channels:
        raise ValueError("El ECG a su frecuencia nativa se visualiza desde el registro original.")
    original = raw.copy().crop(offset / raw_fs, (stop - 1) / raw_fs).pick(display_channels)
    if not same_rate:
        original.load_data().resample(fs, npad="auto", verbose="ERROR")
        if original.n_times != signal.shape[1]:
            raise ValueError("La duración del EEG original y del procesado difiere tras el remuestreo.")
    indices = {name: index for index, name in enumerate(channels)}
    traces = np.stack([
        original.get_data(picks=[name])[0] if name in cardiac else signal[indices[name]]
        for name in original.ch_names
    ])
    processed = mne.io.RawArray(
        traces.astype(np.float64, copy=False),
        original.info.copy(),
        first_samp=original.first_samp,
        copy=None,
        verbose="ERROR",
    )
    return original, processed


def plot_eeg_comparison(original, processed, *, original_title: str, processed_title: str):
    """Open two Qt browsers and synchronize their time and channel ranges."""
    return plot_eeg_stages(((original_title, original), (processed_title, processed)))


def plot_eeg_stages(stages: tuple[tuple[str, mne.io.BaseRaw], ...]):
    """Open synchronized Qt browsers for recordings with identical axes."""
    open_browser = make_eeg_stage_viewer(stages[0][1])
    return tuple(open_browser(title, raw) for title, raw in stages)


def make_eeg_stage_viewer(reference: mne.io.BaseRaw):
    """Return a function that opens and synchronizes each requested stage."""
    browsers = {}
    syncing = False

    def sync_range(source, axis, bounds):
        nonlocal syncing
        if syncing:
            return
        syncing = True
        try:
            for target in browsers.values():
                # MNE removes the plot when its browser closes.
                plot = getattr(target.mne, "plt", None)
                if target is source or plot is None:
                    continue
                if axis == "x":
                    plot.setXRange(*bounds, padding=0)
                else:
                    plot.setYRange(*bounds, padding=0)
        finally:
            syncing = False

    def open_browser(title: str, raw: mne.io.BaseRaw, *, events=None, event_id=None, event_color="cyan"):
        if (
            raw.ch_names != reference.ch_names
            or raw.info["sfreq"] != reference.info["sfreq"]
            or raw.first_samp != reference.first_samp
            or raw.n_times != reference.n_times
        ):
            raise ValueError("Los visores deben tener los mismos canales y el mismo eje temporal.")

        previous = browsers.get(title)
        if previous is not None and hasattr(previous.mne, "plt"):
            previous.close()
        active = next((browser for browser in browsers.values() if hasattr(browser.mne, "plt")), None)

        mne.viz.set_browser_backend("qt")
        # The Qt browser bounds are relative to the loaded segment.
        title_with_origin = f"{title} | inicio {raw.first_time:.3f} s" if raw.first_samp else title
        browser = raw.plot(
            title=title_with_origin,
            events=events,
            event_id=event_id,
            event_color=event_color,
            order=np.arange(len(reference.ch_names)),
            duration=10,
            n_channels=20,
            show_scrollbars=True,
            show_first_samp=False,
            block=False,
        )
        if active is not None:
            time_bounds, channel_bounds = active.mne.viewbox.viewRange()
            browser.mne.plt.setXRange(*time_bounds, padding=0)
            browser.mne.plt.setYRange(*channel_bounds, padding=0)
        browsers[title] = browser
        browser.mne.plt.sigXRangeChanged.connect(
            lambda _, bounds: sync_range(browser, "x", bounds)
        )
        browser.mne.plt.sigYRangeChanged.connect(
            lambda _, bounds: sync_range(browser, "y", bounds)
        )
        return browser

    return open_browser
