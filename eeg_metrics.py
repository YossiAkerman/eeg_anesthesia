"""Gap audit and spectral, complexity, and variability metrics for the EEG recordings.

Loading, short-gap interpolation, and 2-second epoch selection come from
eeg_analysis. Band edges here follow the metrics brief (alpha 8–12 Hz),
which is not the band set used in eeg_analysis.
"""

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.integrate import trapezoid
from scipy.signal import hilbert, welch
from scipy.stats import linregress

import eeg_analysis as eeg

EPOCH_SECONDS = 2
DISPLAY_ORDER = ("Baseline", "Cut", "IFT")
BANDS = (
    ("Delta", 1.0, 4.0),
    ("Theta", 4.0, 8.0),
    ("Alpha", 8.0, 12.0),
    ("Beta", 12.0, 30.0),
    ("Gamma", 30.0, 60.0),
)
LINE_HZ = (49.0, 51.0)
COMPLEXITY_HZ = (1.0, 45.0)
RELATIVE_COLUMNS = {
    "Delta": "delta_rel_pct",
    "Theta": "theta_rel_pct",
    "Alpha": "alpha_rel_pct",
    "Beta": "beta_rel_pct",
    "Gamma": "gamma_rel_pct",
}
ABSOLUTE_COLUMNS = {
    "Delta": "delta_abs_uv2",
    "Theta": "theta_abs_uv2",
    "Alpha": "alpha_abs_uv2",
    "Beta": "beta_abs_uv2",
    "Gamma": "gamma_abs_uv2",
}
SUMMARY_METRICS = [
    *RELATIVE_COLUMNS.values(),
    *ABSOLUTE_COLUMNS.values(),
    "alpha_delta_ratio",
    "sef95_hz",
    "spectral_slope",
    "fano_factor",
    "lzc",
    "perm_entropy",
    "spectral_entropy",
]
EPOCH_MEDIANS = [
    *RELATIVE_COLUMNS.values(),
    *ABSOLUTE_COLUMNS.values(),
    "alpha_delta_ratio",
    "sef95_hz",
    "lzc",
    "perm_entropy",
    "spectral_entropy",
]
CONDITION_COLORS = {"Baseline": "#1F7A4D", "Cut": "#D4762C", "IFT": "#2F5D8C"}
SUBJECT_COLORS = ("#1B4F72", "#C46B3A", "#5C6B4A", "#6B4C7A")
BAND_COLORS = {
    "Delta": "#7fafd4",
    "Theta": "#8fbf7f",
    "Alpha": "#f0c36a",
    "Beta": "#e08a4f",
    "Gamma": "#b39ddb",
}
BAND_SHADES = {
    "Delta": "#e7f2fa",
    "Theta": "#e7f6e4",
    "Alpha": "#fbf3dc",
    "Beta": "#fbe8da",
    "Gamma": "#f3eef8",
}
STYLE = {
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}


def _ordered(frame):
    """Sort recordings as subject, then Baseline, Cut, IFT."""
    order = {name: index for index, name in enumerate(DISPLAY_ORDER)}
    out = frame.copy()
    out["_order"] = out["condition"].map(order)
    return out.sort_values(["subject_id", "_order"]).drop(columns="_order").reset_index(drop=True)


def _live_channels(signal):
    """Channels that contain at least one finite sample."""
    return [name for name in signal.columns if signal[name].notna().any()]


def _quality_row(record, filled, fill_log, sampling_rate_hz):
    """Completeness of one recording, ignoring channels that are entirely missing."""
    signal = record["eeg"]
    live = _live_channels(signal)
    original = signal[live]
    n_values = int(original.size)
    limit = eeg.sample_count(eeg.SHORT_GAP_SECONDS, sampling_rate_hz)
    long_gaps = 0
    for channel in live:
        missing = signal[channel].isna().to_numpy()
        long_gaps += sum(stop - start > limit for start, stop in eeg.true_runs(missing))
    interpolated = fill_log.loc[
        fill_log["channel"].isin(live) & (fill_log["method"] == "linear"), "n_samples"
    ].sum()
    return dict(
        subject_id=record["subject_id"],
        condition=record["condition"],
        duration_sec=len(signal) / sampling_rate_hz,
        orig_missing_pct=100 * float(original.isna().to_numpy().mean()),
        interpolated_pct=100 * float(interpolated) / n_values,
        unfilled_nan_pct=100 * float(filled[live].isna().to_numpy().mean()),
        long_gaps_count=int(long_gaps),
    )


def _integrate(frequency, psd, low, high):
    """Trapezoidal power from low to high, with the edges included."""
    points = np.r_[low, frequency[(frequency > low) & (frequency < high)], high]
    return float(trapezoid(np.interp(points, frequency, psd), x=points))


def _sef95(frequency, psd):
    """Frequency at which 95% of 1–45 Hz power has accumulated."""
    keep = (frequency >= 1.0) & (frequency <= 45.0)
    freqs, power = frequency[keep], psd[keep]
    pieces = (power[:-1] + power[1:]) * 0.5 * np.diff(freqs)
    cumulative = np.cumsum(pieces)
    total = cumulative[-1]
    if total <= 0:
        return np.nan
    index = min(int(np.searchsorted(cumulative, 0.95 * total)), cumulative.size - 1)
    return float(freqs[index + 1])


def _spectral_slope(frequency, psd):
    """Slope of log10(PSD) versus log10(frequency) on 1–40 Hz, excluding 7–14 Hz."""
    keep = (
        (frequency >= 1.0)
        & (frequency <= 40.0)
        & ~((frequency >= 7.0) & (frequency <= 14.0))
        & (psd > 0)
    )
    if int(keep.sum()) < 3:
        return np.nan
    return float(linregress(np.log10(frequency[keep]), np.log10(psd[keep])).slope)


def _spectral_entropy(frequency, psd):
    """Shannon entropy of the 1–45 Hz PSD, divided by log2 of the bin count."""
    power = psd[(frequency >= 1.0) & (frequency <= 45.0)]
    total = power.sum()
    if total <= 0 or power.size < 2:
        return np.nan
    probability = power[power > 0] / total
    entropy = -np.sum(probability * np.log2(probability))
    return float(entropy / np.log2(power.size))


def _lz76(sequence):
    """Number of LZ76 phrases in a binary sequence."""
    complexity = prefix = length = longest = 1
    pointer = 0
    n = len(sequence)
    while prefix + length <= n:
        if sequence[pointer + length - 1] == sequence[prefix + length - 1]:
            length += 1
            continue
        longest = max(length, longest)
        pointer += 1
        if pointer == prefix:
            complexity += 1
            prefix += longest
            pointer = 0
            longest = 1
        length = 1
    if length != 1:
        complexity += 1
    return complexity


def _lzc(values):
    """LZ76 of the signal thresholded at the median Hilbert envelope, over n / log2(n)."""
    binary = (values > np.median(np.abs(hilbert(values)))).astype(np.uint8)
    n = binary.size
    return _lz76(binary) / (n / np.log2(n))


def _permutation_entropy(values, m=3, tau=1):
    """Normalized permutation entropy. m=3 has 6 possible orderings."""
    count = values.size - (m - 1) * tau
    embedded = np.column_stack([values[i * tau:i * tau + count] for i in range(m)])
    _, counts = np.unique(np.argsort(embedded, axis=1), axis=0, return_counts=True)
    probability = counts / counts.sum()
    entropy = -np.sum(probability * np.log2(probability))
    return float(entropy / np.log2(6))


def _fano(power):
    """Var(P) / Mean(P) of positive band power across epochs."""
    power = np.asarray(power, dtype=float)
    mean = power.mean()
    if mean <= 0:
        return np.nan
    return float(power.var(ddof=0) / mean)


def _periodogram(values, sampling_rate_hz):
    nperseg = eeg.sample_count(EPOCH_SECONDS, sampling_rate_hz)
    return welch(
        values,
        fs=sampling_rate_hz,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
        average="mean",
    )


def _epoch_records(epochs, sampling_rate_hz):
    """Per-epoch, per-channel metrics. PSD arrays are kept beside the table."""
    records = []
    psd_bank = defaultdict(list)
    epoch_spectra = []
    frequency = None
    for epoch in epochs:
        filtered, _ = eeg.bandpass_recording(
            epoch["data"], sampling_rate_hz=sampling_rate_hz, passband=COMPLEXITY_HZ
        )
        channel_psd = []
        identity = (epoch["subject_id"], epoch["condition"])
        for channel in epoch["data"]:
            values = epoch["data"][channel].to_numpy(dtype=float)
            frequency, psd = _periodogram(values, sampling_rate_hz)
            cleaned = psd.copy()
            cleaned[(frequency >= LINE_HZ[0]) & (frequency <= LINE_HZ[1])] = 0.0
            absolute = {
                name: _integrate(frequency, cleaned, low, high) for name, low, high in BANDS
            }
            total = sum(absolute.values())
            filtered_values = filtered[channel].to_numpy(dtype=float)
            entropy_frequency, entropy_psd = _periodogram(filtered_values, sampling_rate_hz)
            row = dict(
                subject_id=epoch["subject_id"],
                condition=epoch["condition"],
                channel=channel,
                total_power=total,
                alpha_delta_ratio=absolute["Alpha"] / absolute["Delta"],
                sef95_hz=_sef95(frequency, psd),
                lzc=_lzc(filtered_values),
                perm_entropy=_permutation_entropy(filtered_values),
                spectral_entropy=_spectral_entropy(entropy_frequency, entropy_psd),
            )
            for name, column in ABSOLUTE_COLUMNS.items():
                row[column] = absolute[name]
            for name, column in RELATIVE_COLUMNS.items():
                row[column] = 100.0 * absolute[name] / total
            records.append(row)
            channel_psd.append(psd)
            psd_bank[(*identity, channel)].append(psd)
        epoch_spectra.append(
            dict(subject_id=identity[0], condition=identity[1], psd=np.median(channel_psd, axis=0))
        )
    return frequency, pd.DataFrame(records), psd_bank, epoch_spectra


def _by_channel(records, frequency, psd_bank):
    """One row per channel: epoch medians, plus slope and Fano across epochs."""
    grouped = records.groupby(["subject_id", "condition", "channel"], as_index=False)[EPOCH_MEDIANS].median()
    fano = (
        records.groupby(["subject_id", "condition", "channel"])["total_power"]
        .apply(_fano)
        .rename("fano_factor")
        .reset_index()
    )
    slopes = pd.DataFrame(
        [
            dict(
                subject_id=subject,
                condition=condition,
                channel=channel,
                spectral_slope=_spectral_slope(frequency, np.median(psds, axis=0)),
            )
            for (subject, condition, channel), psds in psd_bank.items()
        ]
    )
    keys = ["subject_id", "condition", "channel"]
    return grouped.merge(fano, on=keys).merge(slopes, on=keys)


def _spectra(frequency, epoch_spectra):
    """Median and IQR of the within-epoch, across-channel median PSD."""
    keep = (frequency >= 1.0) & (frequency <= 60.0)
    traces = []
    frame = pd.DataFrame(epoch_spectra)
    for (subject, condition), group in frame.groupby(["subject_id", "condition"], sort=False):
        stack = np.vstack(group["psd"].to_list())[:, keep]
        traces.append(
            dict(
                subject_id=subject,
                condition=condition,
                median=np.median(stack, axis=0),
                q25=np.percentile(stack, 25, axis=0),
                q75=np.percentile(stack, 75, axis=0),
            )
        )
    return {"frequency": frequency[keep], "traces": traces}


def _shares_from_absolute(frame):
    """Relative power and alpha/delta from the absolute powers on the same row.

    A median of each band's percentage does not add to 100. The share of the
    median absolute power does, and it matches the stacked bars.
    """
    out = frame.copy()
    columns = list(ABSOLUTE_COLUMNS.values())
    absolute = out[columns].to_numpy(dtype=float)
    totals = absolute.sum(axis=1, keepdims=True)
    shares = np.divide(100.0 * absolute, totals, out=np.zeros_like(absolute), where=totals > 0)
    for column, values in zip(RELATIVE_COLUMNS.values(), shares.T):
        out[column] = values
    out["alpha_delta_ratio"] = out["alpha_abs_uv2"] / out["delta_abs_uv2"]
    return out


def _check(frame):
    assert not frame.isna().all().any()
    return frame


def run(data_dir="data"):
    """Load recordings, fill short gaps, and return quality, biomarker, and plot data."""
    dataset = eeg.load_recordings(data_dir)
    sampling_rate_hz = dataset["sampling_rate_hz"]
    matched = eeg.common_channels(dataset)
    quality_rows = []
    epochs = []
    for record in dataset["recordings"].values():
        filled, fill_log = eeg.fill_short_gaps(record["eeg"], sampling_rate_hz=sampling_rate_hz)
        quality_rows.append(_quality_row(record, filled, fill_log, sampling_rate_hz))
        report, accepted = eeg.prepare_recording(
            filled,
            record["subject_id"],
            record["condition"],
            matched[record["subject_id"]],
            sampling_rate_hz,
            EPOCH_SECONDS,
        )
        quality_rows[-1]["valid_epochs_2s"] = int(report["n_usable_epochs"])
        quality_rows[-1]["valid_epochs_pct"] = 100.0 * report["n_usable_epochs"] / report["n_full_epochs"]
        epochs.extend(accepted)

    frequency, records, psd_bank, epoch_spectra = _epoch_records(epochs, sampling_rate_hz)
    by_channel = _ordered(_shares_from_absolute(_by_channel(records, frequency, psd_bank)))
    biomarkers = _ordered(
        _shares_from_absolute(
            by_channel.groupby(["subject_id", "condition"], as_index=False)[SUMMARY_METRICS].median()
        )
    )
    quality = _ordered(pd.DataFrame(quality_rows))[
        [
            "subject_id",
            "condition",
            "duration_sec",
            "orig_missing_pct",
            "interpolated_pct",
            "unfilled_nan_pct",
            "long_gaps_count",
            "valid_epochs_2s",
            "valid_epochs_pct",
        ]
    ]
    return dict(
        quality=_check(quality),
        biomarkers=_check(biomarkers),
        by_channel=by_channel,
        spectra=_spectra(frequency, epoch_spectra),
    )


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_integrity(quality):
    """Stacked share of original, interpolated, and still-missing samples."""
    frame = _ordered(quality)
    labels = [f"{row.subject_id}   {row.condition}" for row in frame.itertuples()]
    original = 100 - frame["orig_missing_pct"].to_numpy()
    interpolated = frame["interpolated_pct"].to_numpy()
    unfilled = frame["unfilled_nan_pct"].to_numpy()
    y = np.arange(len(frame))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8.4, 4.4))
        ax.barh(y, original, color="#1F7A4D", label="Original finite samples")
        ax.barh(y, interpolated, left=original, color="#E6B325", label="Interpolated gaps (≤ 100 ms)")
        ax.barh(y, unfilled, left=original + interpolated, color="#C8C2B8", label="Unfilled NaN gaps")
        for index, epochs in enumerate(frame["valid_epochs_2s"]):
            ax.text(101, index, f"{int(epochs)} epochs", va="center", ha="left", fontsize=9, color="#333333")
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 122)
        ax.set_xlabel("Share of samples (%)")
        ax.set_title("Signal integrity after short-gap interpolation")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3)
        _clean(ax)
        fig.tight_layout()
        plt.show()


def plot_psd(spectra):
    """Median Welch PSD and inter-epoch IQR, one panel per subject."""
    frequency = spectra["frequency"]
    subjects = sorted({row["subject_id"] for row in spectra["traces"]})
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(subjects), figsize=(5.4 * len(subjects), 4.6), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, subject in zip(axes, subjects):
            for name, low, high in BANDS:
                ax.axvspan(low, high, color=BAND_SHADES[name], zorder=0)
            for condition in DISPLAY_ORDER:
                row = next(
                    item for item in spectra["traces"]
                    if item["subject_id"] == subject and item["condition"] == condition
                )
                color = CONDITION_COLORS[condition]
                ax.fill_between(frequency, row["q25"], row["q75"], color=color, alpha=0.22, linewidth=0)
                ax.plot(frequency, row["median"], color=color, linewidth=1.7, label=condition)
            ax.set_yscale("log")
            ax.set_xlim(1, 60)
            ax.set_xlabel("Frequency (Hz)")
            ax.set_title(f"Subject {subject}")
            _clean(ax)
        axes[0].set_ylabel("PSD (µV²/Hz)")
        conditions = [
            Line2D([0], [0], color=CONDITION_COLORS[name], linewidth=1.7, label=name)
            for name in DISPLAY_ORDER
        ]
        bands = [
            Patch(facecolor=BAND_SHADES[name], edgecolor="#bbbbbb", label=name)
            for name, _, _ in BANDS
        ]
        fig.legend(handles=conditions, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
        fig.legend(handles=bands, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.12))
        fig.suptitle("Welch PSD, median across epochs (shaded IQR)", y=1.14)
        fig.tight_layout()
        plt.show()


def plot_relative_power(biomarkers):
    """100% stacked relative band power for each subject and condition."""
    frame = _ordered(biomarkers)
    labels = [f"{row.subject_id}\n{row.condition}" for row in frame.itertuples()]
    x = np.arange(len(frame))
    bottom = np.zeros(len(frame))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8.6, 4.8))
        for band, column in RELATIVE_COLUMNS.items():
            height = frame[column].to_numpy()
            ax.bar(x, height, bottom=bottom, width=0.72, color=BAND_COLORS[band], label=band)
            for position, value, start in zip(x, height, bottom):
                if value >= 8:
                    ax.text(
                        position, start + value / 2, f"{value:.0f}",
                        ha="center", va="center", fontsize=8, color="#1c1c1c",
                    )
            bottom = bottom + height
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Relative power (%)")
        ax.set_title("Share of 1–60 Hz power by band")
        ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14))
        _clean(ax)
        fig.tight_layout()
        plt.show()


def plot_biomarkers(by_channel):
    """Per-channel biomarker distributions for each subject and condition."""
    metrics = (
        ("lzc", "LZC"),
        ("perm_entropy", "Permutation entropy"),
        ("spectral_entropy", "Spectral entropy"),
        ("spectral_slope", "Spectral slope (1/f)"),
        ("sef95_hz", "SEF95 (Hz)"),
        ("fano_factor", "Fano factor"),
    )
    subjects = sorted(by_channel["subject_id"].unique())
    colors = {subject: SUBJECT_COLORS[index % len(SUBJECT_COLORS)] for index, subject in enumerate(subjects)}
    width = 0.32
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.2))
        for ax, (column, title) in zip(axes.ravel(), metrics):
            collected = []
            for index, subject in enumerate(subjects):
                subset = by_channel[by_channel["subject_id"] == subject]
                series = [
                    subset.loc[subset["condition"] == condition, column].to_numpy()
                    for condition in DISPLAY_ORDER
                ]
                collected.append(series)
                offset = (index - (len(subjects) - 1) / 2) * width
                positions = np.arange(len(DISPLAY_ORDER)) + offset
                boxes = ax.boxplot(
                    series,
                    positions=positions,
                    widths=width * 0.88,
                    patch_artist=True,
                    medianprops={"color": "black", "linewidth": 1.2},
                    flierprops={"marker": "o", "markersize": 3, "alpha": 0.45},
                )
                for patch in boxes["boxes"]:
                    patch.set_facecolor(colors[subject])
                    patch.set_alpha(0.78)
                for position, values in zip(positions, series):
                    median = float(np.median(values))
                    ax.scatter(position, median, s=16, color="black", zorder=4)
                    ax.annotate(
                        f"{median:.2f}",
                        (position, _upper_whisker(values)),
                        textcoords="offset points",
                        xytext=(0, 2 + 9 * index),
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        color="#222222",
                    )
            lowers = [_lower_whisker(values) for series in collected for values in series]
            uppers = [_upper_whisker(values) for series in collected for values in series]
            span = max(max(uppers) - min(lowers), 1e-6)
            ax.set_ylim(min(lowers) - 0.08 * span, max(uppers) + 0.48 * span)
            ax.set_xticks(np.arange(len(DISPLAY_ORDER)), DISPLAY_ORDER)
            ax.set_xlim(-0.55, len(DISPLAY_ORDER) - 0.45)
            ax.set_title(title)
            _clean(ax)
        handles = [
            Patch(facecolor=colors[subject], edgecolor="none", alpha=0.78, label=f"Subject {subject}")
            for subject in subjects
        ]
        fig.legend(handles=handles, loc="upper center", ncol=len(subjects), frameon=False, bbox_to_anchor=(0.5, 0.975))
        fig.suptitle("Core biomarkers across conditions", y=1.02)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        plt.show()


def _upper_whisker(values):
    q1, q3 = np.percentile(values, [25, 75])
    inside = values[values <= q3 + 1.5 * (q3 - q1)]
    return float(np.max(inside if inside.size else values))


def _lower_whisker(values):
    q1, q3 = np.percentile(values, [25, 75])
    inside = values[values >= q1 - 1.5 * (q3 - q1)]
    return float(np.min(inside if inside.size else values))


def main():
    result = run("data")
    print(result["quality"].round(3).to_string(index=False))
    print(result["biomarkers"].round(3).to_string(index=False))
    plot_integrity(result["quality"])
    plot_psd(result["spectra"])
    plot_relative_power(result["biomarkers"])
    plot_biomarkers(result["by_channel"])
    print(f"channel rows: {len(result['by_channel'])}")


if __name__ == "__main__":
    main()
