"""EEG analysis after a linear fill of short gaps.

A short gap is at most 0.1 s and has observed samples on both sides.
Medium and long gaps stay missing. PCHIP and splines are not used here.
The analysis window is one of 2, 3, 4, or 5 seconds, chosen by retained time.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import butter, sosfiltfilt, welch

# Acquisition information supplied with the project, not inferred from CSV values.
SAMPLING_RATE_HZ = 500
CONDITIONS = ("Baseline", "IFT", "Cut")
PASSBAND_HZ = (1.0, 60.0)
FILTER_ORDER = 4
# Short gaps are filled. Medium stops at 0.5 s and is only a length label.
SHORT_GAP_SECONDS = 0.1
MAX_GAP_SECONDS = 0.5
CANDIDATE_SECONDS = (2, 3, 4, 5)
WELCH_SECONDS = 2  # 500 * 2 = 1000 samples; frequency spacing = 1 / 2 Hz.
FREQUENCY_BANDS = (
    ("Delta", 1, 4), ("Theta", 4, 8), ("Alpha", 8, 13),
    ("Beta", 13, 30), ("Gamma", 30, 60),
)
FANO_Z_THRESHOLD = 2.0
EPOCH_KEYS = ("subject_id", "condition", "start_sample")
METRIC_COLUMNS = [name for name, _, _ in FREQUENCY_BANDS] + ["exponent", "lzc", "fano_factor", "n_epochs"]


def sample_count(seconds, sampling_rate_hz):
    """Convert a duration to samples; reject non-positive or fractional counts."""
    count = float(seconds) * sampling_rate_hz
    if not np.isfinite(count) or count <= 0 or not count.is_integer():
        raise ValueError("Duration must give a positive whole number of samples.")
    return int(count)


def true_runs(mask):
    """Return (start, stop) pairs for True runs; stop is exclusive, like slicing."""
    changes = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))


def recording_name(filename):
    """Read subject and condition from names such as 014_surgery_filtered(1).csv."""
    subject, separator, label = Path(filename).stem.partition("_")
    if not separator or not subject.isdigit():
        raise ValueError(f"Unknown recording name: {filename}")
    for token, condition in (("baseline", "Baseline"), ("ift", "IFT"),
                             ("surgery", "Cut"), ("cut", "Cut")):
        if token in label.lower():
            return subject, condition
    raise ValueError(f"Unknown condition in {filename}")


def load_recordings(data_dir="data", sampling_rate_hz=SAMPLING_RATE_HZ):
    """Load numeric Ch* columns; preserve NaNs and reject invalid cells."""
    sample_count(1, sampling_rate_hz)
    paths = sorted(Path(data_dir).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV recordings in {Path(data_dir).resolve()}")
    records = {}
    for path in paths:
        subject, condition = recording_name(path.name)
        key = f"{subject}_{condition}"
        if key in records:
            raise ValueError(f"Duplicate subject/condition: {key}")
        table = pd.read_csv(path)
        channels = {}
        for column in table:
            match = re.fullmatch(r"ch(\d+)", str(column).strip(), flags=re.IGNORECASE)
            if match:
                channels[column] = f"Ch{int(match[1])}"
        if not channels or len(set(channels.values())) != len(channels):
            raise ValueError(f"Missing or duplicate channel names in {path.name}")
        try:
            signal = table[list(channels)].apply(pd.to_numeric, errors="raise").astype(float)
        except (ValueError, TypeError) as error:
            raise ValueError(f"Non-numeric EEG cell in {path.name}: {error}") from error
        if signal.empty or np.isinf(signal.to_numpy()).any():
            raise ValueError(f"Empty recording or infinite EEG value in {path.name}")
        signal = signal.rename(columns=channels)
        signal = signal[sorted(signal, key=lambda name: int(name[2:]))]
        records[key] = dict(subject_id=subject, condition=condition, source_file=path.name,
                            eeg=signal, other=table.drop(columns=list(channels)))
    records = dict(sorted(records.items(), key=lambda item: (
        item[1]["subject_id"], CONDITIONS.index(item[1]["condition"]))))
    return dict(sampling_rate_hz=sampling_rate_hz, recordings=records)


def recording_summary(dataset):
    """Describe each whole file. Missing percentages include fully empty channels."""
    rows = []
    for record in dataset["recordings"].values():
        signal = record["eeg"]
        empty = signal.columns[signal.isna().all()].tolist()
        rows.append(dict(subject_id=record["subject_id"], condition=record["condition"],
                         source_file=record["source_file"], n_samples=len(signal),
                         duration_seconds=len(signal) / dataset["sampling_rate_hz"],
                         n_channels=len(signal.columns), channels_with_data=len(signal.columns)-len(empty),
                         missing_percent=100 * signal.isna().to_numpy().mean(),
                         empty_channels=", ".join(empty)))
    return pd.DataFrame(rows)


def common_channels(dataset):
    """Choose the same available channel names across all recordings of a subject."""
    common = {}
    for record in dataset["recordings"].values():
        subject, signal = record["subject_id"], record["eeg"]
        available = set(signal.columns[signal.notna().any()])
        common[subject] = common.get(subject, available) & available
    return {subject: sorted(names, key=lambda name: int(name[2:]))
            for subject, names in common.items()}


def classify_missing_gaps(dataset):
    """Locate original NaN runs. Categories describe length; they do not fill anything."""
    rows = []
    fs = dataset["sampling_rate_hz"]
    for record in dataset["recordings"].values():
        signal = record["eeg"]
        for channel in signal:
            for start, stop in true_runs(signal[channel].isna().to_numpy()):
                length = stop - start
                if length == len(signal):
                    category = "Complete"
                elif length == 1:
                    category = "Single"
                elif length <= sample_count(SHORT_GAP_SECONDS, fs):
                    category = "Short"
                elif length <= sample_count(MAX_GAP_SECONDS, fs):
                    category = "Medium"
                else:
                    category = "Long"
                rows.append((record["subject_id"], record["condition"], channel, start,
                             stop - 1, length, length / fs, category))
    columns = ["subject_id", "condition", "channel", "start_sample", "end_sample",
               "gap_length_samples", "gap_seconds", "gap_category"]
    details = pd.DataFrame(rows, columns=columns)
    summary = details.groupby(["subject_id", "condition", "gap_category"]).size().unstack(fill_value=0)
    index = pd.MultiIndex.from_tuples(
        [(r["subject_id"], r["condition"]) for r in dataset["recordings"].values()],
        names=["subject_id", "condition"])
    summary = summary.reindex(index=index, columns=["Single", "Short", "Medium", "Long", "Complete"], fill_value=0)
    return summary.fillna(0).astype(int).reset_index(), details


def fill_short_gaps(signal, max_gap_seconds=SHORT_GAP_SECONDS, sampling_rate_hz=SAMPLING_RATE_HZ):
    """Copy the signal and draw a straight line across each interior gap of at most 0.1 s.

    The line uses only the observed samples on that channel. A medium gap, a long
    gap, an empty channel, and a gap with no sample on one side stay NaN.
    """
    limit = sample_count(max_gap_seconds, sampling_rate_hz)
    filled, rows = signal.copy(), []
    for channel in signal:
        values = signal[channel].to_numpy(dtype=float)
        known = np.flatnonzero(np.isfinite(values))
        column = filled.columns.get_loc(channel)
        for start, stop in true_runs(np.isnan(values)):
            length = stop - start
            method = "unfilled"
            interior = known.size >= 2 and known[0] < start and stop <= known[-1]
            if length <= limit and interior:
                missing = np.arange(start, stop)
                filled.iloc[start:stop, column] = np.interp(missing, known, values[known])
                method = "linear"
            rows.append((channel, start, stop - 1, length, method))
    log = pd.DataFrame(rows, columns=["channel", "start_sample", "end_sample", "n_samples", "method"])
    return filled, log


def bandpass_recording(signal, sampling_rate_hz=SAMPLING_RATE_HZ,
                       passband=PASSBAND_HZ, order=FILTER_ORDER):
    """Filter each finite run separately. A run too short for sosfiltfilt stays NaN."""
    sos = butter(order, passband, btype="bandpass", fs=sampling_rate_hz, output="sos")
    padlen = 3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))
    result = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    filtered_runs = short_runs = 0
    for channel in signal:
        values = signal[channel].to_numpy()
        column = result.columns.get_loc(channel)
        for start, stop in true_runs(np.isfinite(values)):
            if stop - start <= padlen:
                short_runs += 1
                continue
            result.iloc[start:stop, column] = sosfiltfilt(sos, values[start:stop], padlen=padlen)
            filtered_runs += 1
    return result, dict(filtered_runs=filtered_runs, excluded_short_runs=short_runs, pad_samples=int(padlen))


def prepare_recording(filtered, subject_id, condition, channels,
                      sampling_rate_hz=SAMPLING_RATE_HZ, epoch_seconds=2):
    """Keep fixed-grid epochs whose matched channels are finite and non-constant."""
    if filtered.empty:
        raise ValueError("Cannot prepare epochs from an empty recording")
    missing_names = [name for name in channels if name not in filtered.columns]
    if missing_names:
        raise ValueError(f"Channels not in the recording: {missing_names}")
    length = sample_count(epoch_seconds, sampling_rate_hz)
    epochs, missing, flat = [], 0, 0
    n_full = len(filtered) // length
    for start in range(0, n_full * length, length):
        block = filtered.iloc[start:start + length][channels]
        values = block.to_numpy(dtype=float)
        if not channels or not np.isfinite(values).all():
            missing += 1
            continue
        if (block.std(ddof=0) == 0).any():
            flat += 1
            continue
        epochs.append(dict(subject_id=subject_id, condition=condition,
                           start_sample=start, data=block.reset_index(drop=True)))
    seconds_used = len(epochs) * epoch_seconds
    report = dict(subject_id=subject_id, condition=condition, n_channels=len(channels),
                  channels_used=", ".join(channels), duration_seconds=len(filtered) / sampling_rate_hz,
                  n_full_epochs=n_full, n_usable_epochs=len(epochs), rejected_missing=missing,
                  rejected_flat=flat, seconds_used=seconds_used,
                  retained_percent=100 * seconds_used * sampling_rate_hz / len(filtered),
                  tail_seconds=(len(filtered) % length) / sampling_rate_hz)
    return report, epochs


def prepare_dataset(dataset, filtered_recordings, epoch_seconds):
    """Match channels within each subject and collect its epochs."""
    channels = common_channels(dataset)
    reports, epochs = [], []
    for key, record in dataset["recordings"].items():
        report, accepted = prepare_recording(
            filtered_recordings[key], record["subject_id"], record["condition"],
            channels[record["subject_id"]], dataset["sampling_rate_hz"], epoch_seconds)
        reports.append(report)
        epochs.extend(accepted)
    return pd.DataFrame(reports), epochs


def compare_epoch_lengths(dataset, filtered_recordings, lengths=CANDIDATE_SECONDS,
                          welch_seconds=WELCH_SECONDS):
    """Count retained seconds at each candidate length. No metric is computed here."""
    fs = dataset["sampling_rate_hz"]
    welch_n = sample_count(welch_seconds, fs)
    hop = welch_n // 2
    comparisons = []
    for seconds in lengths:
        epoch_n = sample_count(seconds, fs)
        if epoch_n < welch_n:
            raise ValueError("Epoch cannot be shorter than its Welch segment")
        report, _ = prepare_dataset(dataset, filtered_recordings, epoch_seconds=seconds)
        report.insert(0, "epoch_seconds", seconds)
        report["welch_segments_per_epoch"] = 1 + (epoch_n - welch_n) // hop
        comparisons.append(report)
    return pd.concat(comparisons, ignore_index=True)


def select_epoch_seconds(comparison):
    """Pick the length with the most retained seconds. A tie goes to the longer length."""
    totals = comparison.groupby("epoch_seconds")["seconds_used"].sum()
    if totals.empty:
        raise ValueError("Epoch comparison is empty")
    best = totals.max()
    tied = totals.index[np.isclose(totals.to_numpy(), best)]
    return int(max(tied))


def epoch_channels(epochs):
    """Yield metadata, channel, and samples; reject a non-finite channel."""
    for epoch in epochs:
        info = {key: epoch[key] for key in EPOCH_KEYS}
        for channel in epoch["data"]:
            values = epoch["data"][channel].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite samples in {info}, {channel}")
            yield info, channel, values


def welch_band_power(epochs, sampling_rate_hz=SAMPLING_RATE_HZ, segment_seconds=WELCH_SECONDS):
    """Return band powers and linear PSD for every epoch and channel."""
    nperseg = sample_count(segment_seconds, sampling_rate_hz)
    if sampling_rate_hz / 2 < PASSBAND_HZ[1]:
        raise ValueError("Requested frequency bands exceed the Nyquist frequency")
    bands, spectra = [], []
    for info, channel, values in epoch_channels(epochs):
        if nperseg > len(values):
            raise ValueError("Welch segment cannot exceed the epoch length")
        frequency, psd = welch(values, fs=sampling_rate_hz, window="hann",
                              nperseg=nperseg, noverlap=nperseg // 2,
                              detrend="constant", scaling="density", average="mean")
        in_range = (frequency >= PASSBAND_HZ[0]) & (frequency <= PASSBAND_HZ[1])
        spectra.extend({**info, "channel": channel, "frequency": f, "power": p}
                       for f, p in zip(frequency[in_range], psd[in_range]))
        absolute = {}
        for name, low, high in FREQUENCY_BANDS:
            points = np.r_[low, frequency[(frequency > low) & (frequency < high)], high]
            absolute[name] = trapezoid(np.interp(points, frequency, psd), x=points)
        total = sum(absolute.values())
        bands.extend({**info, "channel": channel, "band": name, "absolute_power": value,
                      "relative_power": value / total if total > 0 else np.nan}
                     for name, value in absolute.items())
    return (pd.DataFrame(bands, columns=[*EPOCH_KEYS, "channel", "band", "absolute_power", "relative_power"]),
            pd.DataFrame(spectra, columns=[*EPOCH_KEYS, "channel", "frequency", "power"]))


def spectral_exponent(spectra, fit_range=PASSBAND_HZ, mode="fixed"):
    """Fit each channel's mean PSD. Linear input; specparam works in log10."""
    from specparam import SpectralModel
    from specparam.modutils.errors import FitError

    keys = ["subject_id", "condition", "channel"]
    fits, curves = [], []
    if not 0 < fit_range[0] < fit_range[1]:
        raise ValueError("Fit range must have increasing positive bounds")
    averaged = spectra.groupby(keys + ["frequency"], as_index=False)["power"].mean()
    for identity, group in averaged.groupby(keys):
        info = dict(zip(keys, identity))
        if fit_range[0] < group["frequency"].min() or fit_range[1] > group["frequency"].max():
            raise ValueError(f"Requested fit range is not covered by the PSD: {info}")
        part = group[group["frequency"].between(*fit_range)].sort_values("frequency")
        frequency, power = part["frequency"].to_numpy(), part["power"].to_numpy()
        if len(frequency) < 3 or not np.isfinite(power).all() or (power <= 0).any():
            fits.append({**info, "status": "invalid PSD or fewer than three points"})
            continue
        model = SpectralModel(aperiodic_mode=mode, peak_width_limits=(2 * np.diff(frequency).min(), 12),
                              verbose=False, debug=True)
        try:
            model.fit(frequency, power, freq_range=fit_range)
        except FitError as error:
            fits.append({**info, "status": f"fit failed: {error}"})
            continue
        if not model.results.has_model:
            fits.append({**info, "status": "fit returned no model"})
            continue
        exponent = float(model.get_params("aperiodic", "exponent"))
        offset = float(model.get_params("aperiodic", "offset"))
        knee = float(model.get_params("aperiodic", "knee")) if mode == "knee" else 0
        fits.append({**info, "exponent": exponent, "offset": offset, "knee": knee,
                     "r_squared": float(model.get_metrics("gof", "rsquared")),
                     "mae_log10": float(model.get_metrics("error", "mae")), "status": "ok"})
        aperiodic = 10**offset / (knee + frequency**exponent)
        full_model = 10**model.results.model.modeled_spectrum
        curves.extend({**info, "frequency": f, "mean_power": p, "aperiodic_power": ap,
                       "model_power": fit} for f, p, ap, fit in zip(frequency, power, aperiodic, full_model))
    fit_table = pd.DataFrame(fits, columns=keys + ["exponent", "offset", "knee", "r_squared", "mae_log10", "status"])
    fit_table["fit_low_hz"], fit_table["fit_high_hz"], fit_table["mode"] = *fit_range, mode
    return fit_table, pd.DataFrame(curves, columns=keys + ["frequency", "mean_power", "aperiodic_power", "model_power"])


def lempel_ziv_complexity(epochs):
    """Mean-threshold binary LZC per epoch and channel, normalized by sequence length."""
    from antropy import lziv_complexity

    rows = []
    for info, channel, values in epoch_channels(epochs):
        binary = (values > values.mean()).astype(int)
        rows.append({**info, "channel": channel, "lzc": lziv_complexity(binary, normalize=True)})
    return pd.DataFrame(rows, columns=[*EPOCH_KEYS, "channel", "lzc"])


def fano_factor(epochs, sampling_rate_hz=SAMPLING_RATE_HZ, threshold=FANO_Z_THRESHOLD, bin_samples=1):
    """Fano of summed excursion-peak counts. One event at each excursion extreme."""
    if threshold <= 0 or not np.isfinite(threshold) or bin_samples < 1 or int(bin_samples) != bin_samples:
        raise ValueError("Use a positive threshold and a positive integer bin_samples")
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be positive and finite")
    bin_samples = int(bin_samples)
    summaries, traces = [], []
    for epoch in epochs:
        info = {key: epoch[key] for key in EPOCH_KEYS}
        data = epoch["data"].to_numpy(dtype=float)
        scale = data.std(axis=0)
        if not data.shape[1] or not np.isfinite(data).all() or (scale == 0).any():
            raise ValueError(f"Fano needs finite, nonconstant matched channels: {info}")
        if bin_samples > len(data):
            raise ValueError("Fano bin cannot be longer than the epoch")
        z_scores = (data - data.mean(axis=0)) / scale
        events = np.zeros(len(data), dtype=int)
        for values in z_scores.T:
            for sign in (1, -1):
                signed = sign * values
                for start, stop in true_runs(signed > threshold):
                    events[start + np.argmax(signed[start:stop])] += 1
        n_bins = len(events) // bin_samples
        counts = events[:n_bins * bin_samples].reshape(n_bins, bin_samples).sum(axis=1)
        mean = counts.mean()
        summaries.append({**info, "fano_factor": counts.var(ddof=0) / mean if mean else np.nan,
                          "mean_event_count": mean, "n_events": int(counts.sum()),
                          "n_channels": data.shape[1], "bin_seconds": bin_samples / sampling_rate_hz,
                          "tail_samples": len(events) % bin_samples})
        traces.extend({**info, "time_seconds": index * bin_samples / sampling_rate_hz,
                       "event_count": int(count)} for index, count in enumerate(counts))
    return (pd.DataFrame(summaries, columns=[*EPOCH_KEYS, "fano_factor", "mean_event_count", "n_events",
                                           "n_channels", "bin_seconds", "tail_samples"]),
            pd.DataFrame(traces, columns=[*EPOCH_KEYS, "time_seconds", "event_count"]))


def metric_summary(epochs, sampling_rate_hz=SAMPLING_RATE_HZ):
    """Mean relative band power, spectral exponent, LZC, and Fano for each recording."""
    columns = ["subject_id", "condition", *METRIC_COLUMNS]
    if not epochs:
        return pd.DataFrame(columns=columns)
    keys = ["subject_id", "condition"]
    bands, spectra = welch_band_power(epochs, sampling_rate_hz)
    relative = (bands.groupby(keys + ["band"])["relative_power"].mean()
                .unstack("band")
                .reindex(columns=[name for name, _, _ in FREQUENCY_BANDS]))
    fits, _ = spectral_exponent(spectra)
    ok = fits.loc[fits["status"] == "ok"]
    lzc = lempel_ziv_complexity(epochs).groupby(keys)["lzc"].mean()
    fano, _ = fano_factor(epochs, sampling_rate_hz)
    counts = (pd.DataFrame([{key: epoch[key] for key in keys} for epoch in epochs])
              .groupby(keys).size().rename("n_epochs"))
    summary = relative.join(lzc.rename("lzc")).join(fano.groupby(keys)["fano_factor"].mean().rename("fano_factor")).join(counts)
    if len(ok):
        summary = summary.join(ok.groupby(keys)["exponent"].mean().rename("exponent"), how="left")
    else:
        summary["exponent"] = np.nan
    return summary.reset_index()[columns]
