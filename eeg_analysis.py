

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, sosfiltfilt, welch

import plot_style

# region PROJECT SETTINGS
# EEG sampling frequency: 500 samples per second, so one sample is 2 ms.
SAMPLING_RATE_HZ = 500
# Display conditions in the same sequence throughout the study.
CONDITION_ORDER = {"Baseline": 0, "IFT": 1, "Cut": 2}

# Gap-length cutoffs for this project, not values taken from the papers.
# At 500 Hz, 50 samples is 100 ms and 250 samples is 500 ms.
GAP_SHORT_MAX = 50
GAP_MEDIUM_MAX = 250
# endregion


# region SHARED HELPERS
def ordered_recordings(dataset):
    """Recording items sorted by subject, then Baseline, IFT, Cut."""
    return sorted(
        dataset["recordings"].items(),
        key=lambda item: (
            item[1]["subject_id"],
            CONDITION_ORDER.get(item[1]["condition"], len(CONDITION_ORDER)),
            item[0],
        ),
    )


def channel_number(name):
    """Number of a channel column, e.g. 12 for Ch12."""
    return int(str(name)[2:])


def true_runs(mask):
    """First and last index of every consecutive run of True values."""
    # Padding lets np.diff find runs that touch the start or the end.
    padded = np.concatenate(([False], mask, [False]))
    changes = np.diff(padded.astype(np.int8))
    return np.flatnonzero(changes == 1), np.flatnonzero(changes == -1) - 1
# endregion


# region STEP 1 - LOAD AND INSPECT EEG RECORDINGS
# Step 1A - File identification and data loading

# WHAT: Extract the subject ID and recording stage from a CSV filename.
# WHY: Later analyses need consistent labels such as "014" and "Baseline".
# INPUT: A filename, e.g. "014_baseline (1).csv".
# OUTPUT: A pair (subject_id, condition), e.g. ("014", "Baseline").
def recording_name(filename):
    """Read the subject and condition from a CSV file name.

    Example: 014_baseline_filtered.csv is subject 014, Baseline.
    IFT stays IFT. A file named surgery is the Cut condition, the first
    surgical incision. A copy suffix such as " (1)" is ignored.

    Returns the subject id and the condition name.
    """
    stem = Path(filename).stem
    if " (" in stem and stem.endswith(")"):
        base, suffix = stem.rsplit(" (", 1)
        if suffix[:-1].isdigit():
            stem = base

    parts = stem.split("_", 1)
    if len(parts) != 2 or not parts[0].isdigit():
        raise ValueError(f"Cannot read subject and condition from filename: {filename}")

    subject_id, rest = parts
    text = rest.lower()
    if "baseline" in text:
        condition = "Baseline"
    elif "ift" in text:
        condition = "IFT"
    elif "surgery" in text or "cut" in text:
        condition = "Cut"
    else:
        raise ValueError(f"Cannot read the recording condition from filename: {filename}")

    return subject_id, condition



# WHAT: Read every CSV in the data folder and identify EEG columns (Ch1, Ch2, ...).
# WHY: All later analysis steps should use the same organized dataset.
# INPUT: The data directory and EEG sampling frequency.
# OUTPUT: A dictionary containing the sampling rate and all recordings;
#         original NaN values and non-EEG metadata columns are preserved.
def load_recordings(data_dir="data", sampling_rate_hz=SAMPLING_RATE_HZ):
    """Read every EEG CSV in the data folder.

    A column named Ch plus a number (Ch1, Ch2, ...) is an EEG channel.
    The number of channels is taken from the file header. Any other column
    is kept aside as metadata. Missing values stay NaN. If a channel contains
    text that is not a number, those cells are counted and left unchanged.

    Returns the sampling rate and one dictionary per recording. Each
    recording has the subject, condition, source file, EEG table, any
    non-channel columns, and the count of non-numeric cells.
    """
    data_path = Path(data_dir)
    if not data_path.is_dir():
        raise FileNotFoundError(f"Data folder not found: {data_path}")

    # Search only for CSV files and keep the order reproducible.
    csv_paths = sorted(data_path.glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found in {data_path}")

    recordings = {}
    for path in csv_paths:
        subject_id, condition = recording_name(path.name)
        key = f"{subject_id}_{condition}"
        if key in recordings:
            raise ValueError(
                f"More than one file maps to subject {subject_id}, {condition}: {path.name}"
            )

        table = pd.read_csv(path)
        channel_names = []
        other_names = []
        for column in table.columns:
            text = str(column).strip()
            if len(text) > 2 and text[:2].lower() == "ch" and text[2:].isdigit():
                channel_names.append(column)
            else:
                other_names.append(column)
        if not channel_names:
            raise ValueError(f"No EEG channel columns found in {path.name}")

        eeg = table[channel_names].copy()
        n_invalid = 0
        for column in eeg.columns:
            series = eeg[column]
            if pd.api.types.is_numeric_dtype(series):
                eeg[column] = series.astype(float)
                continue
            # Keep real text. Do not turn it into NaN.
            numeric = pd.to_numeric(series, errors="coerce")
            invalid = series.notna() & numeric.isna()
            n_invalid += int(invalid.sum())
            if not invalid.any():
                eeg[column] = numeric

        recordings[key] = {
            "subject_id": subject_id,
            "condition": condition,
            "source_file": path.name,
            "eeg": eeg,
            "other": table[other_names].copy(),
            "n_invalid_values": n_invalid,
        }

    return {
        "sampling_rate_hz": sampling_rate_hz,
        "recordings": recordings,
    }


# Step 1B - Descriptive quality checks

# WHAT: Create one summary row for each EEG recording.
# WHY: Check recording duration, channel availability, and overall missingness.
# INPUT: The dataset returned by load_recordings().
# OUTPUT: A pandas DataFrame with counts, percentages, and empty channels.
# NOTE: Missing percentages include fully empty channels in the denominator.
def recording_summary(dataset):
    """Build one row per recording.

    The row has the subject, condition, file name, number of samples,
    duration in seconds, number of EEG channels, how many of those channels
    contain at least one value, the missing-value count and percentage,
    the channels that are entirely empty, and the count of non-numeric cells.

    Recordings are ordered by subject, then Baseline, IFT, Cut.
    """
    sampling_rate_hz = dataset["sampling_rate_hz"]
    rows = []
    for _, recording in ordered_recordings(dataset):
        eeg = recording["eeg"]
        n_samples = len(eeg)
        n_channels = eeg.shape[1]
        n_missing = int(eeg.isna().sum().sum())
        n_values = n_samples * n_channels
        empty_channels = [column for column in eeg.columns if eeg[column].isna().all()]

        rows.append(
            {
                "subject_id": recording["subject_id"],
                "condition": recording["condition"],
                "source_file": recording["source_file"],
                "n_samples": n_samples,
                "duration_seconds": n_samples / sampling_rate_hz,
                "n_channels": n_channels,
                "n_channels_with_data": n_channels - len(empty_channels),
                "n_missing_values": n_missing,
                "missing_percent": (100.0 * n_missing / n_values) if n_values else np.nan,
                "completely_missing_channels": ", ".join(empty_channels),
                "n_invalid_values": recording["n_invalid_values"],
            }
        )
    return pd.DataFrame(rows)



# WHAT: Calculate the percentage of NaN values for each EEG channel.
# WHY: A recording's overall missing percentage can hide problematic channels.
# INPUT: The loaded dataset.
# OUTPUT: A table: rows are recordings, columns are channels, values are %.
def missing_percent_by_channel(dataset):
    """Missing-value percentage for every recording and EEG channel.

    Each row is one recording. Each column is one channel, in order
    Ch1, Ch2, and so on. A value of 100 means that channel is empty.
    """
    channel_names = sorted(
        {column for recording in dataset["recordings"].values() for column in recording["eeg"].columns},
        key=channel_number,
    )
    rows = {}
    for key, recording in ordered_recordings(dataset):
        eeg = recording["eeg"]
        rows[key] = [
            100.0 * eeg[channel].isna().mean() if channel in eeg.columns else np.nan
            for channel in channel_names
        ]
    return pd.DataFrame.from_dict(rows, orient="index", columns=channel_names)



# WHAT: Display channel-by-channel missing percentages in a heatmap.
# WHY: Colors make channels with many missing samples easy to identify.
# INPUT: The loaded dataset.
# OUTPUT: A Matplotlib figure (does not modify EEG data).
def plot_missing_percentages(dataset):
    """Draw one heatmap of missing-value percentage by recording and channel.

    Returns the matplotlib figure. Darker cells have more missing values.
    """
    table = missing_percent_by_channel(dataset)
    values = table.to_numpy(dtype=float)

    plot_style.apply()
    fig, ax = plt.subplots(figsize=plot_style.SIZE["missing"])
    image = ax.imshow(values, aspect="auto", vmin=0, vmax=100, cmap=plot_style.missing_cmap())
    ax.set_xticks(np.arange(table.shape[1]))
    ax.set_xticklabels(table.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(table.shape[0]))
    ax.set_yticklabels(table.index)
    ax.set_xlabel("EEG channel")
    ax.set_ylabel("Recording")
    ax.set_title("Missing EEG values by recording and channel (%)")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Missing values (%)", color=plot_style.INK)
    colorbar.outline.set_linewidth(0.4)
    colorbar.ax.tick_params(labelsize=plot_style.TICK_SIZE, length=2)

    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            if np.isnan(value):
                label = ""
            elif value == 0:
                label = "0"
            else:
                label = f"{value:.1f}"
            ax.text(
                column_index,
                row_index,
                label,
                ha="center",
                va="center",
                fontsize=plot_style.ANNOTATION_SIZE,
                color=plot_style.text_color_for_value(value),
            )

    return plot_style.finish(fig, grid=None)


# endregion

# region STEP 2 - CLASSIFY MISSING-DATA GAPS

# WHAT: Locate each consecutive run of NaN samples and classify its length.
# WHY: Short, medium, long, and fully missing segments need different handling.
# INPUT: The loaded dataset (500 Hz sampling rate by default).
# OUTPUT: (summary table, detailed gap table, stacked bar-chart figure).
# NOTE: The 1/50/250-sample thresholds are our project choices, not paper rules.
def gap_category(length, n_samples):
    """Name the gap class for a run of missing samples."""
    if length == n_samples:
        return "Complete"
    if length == 1:
        return "Single"
    if length <= GAP_SHORT_MAX:
        return "Short"
    if length <= GAP_MEDIUM_MAX:
        return "Medium"
    return "Long"


def classify_missing_gaps(dataset):
    sampling_rate_hz = dataset["sampling_rate_hz"]
    categories = ["Single", "Short", "Medium", "Long"]
    gap_rows = []
    summary_rows = []
    for _, recording in ordered_recordings(dataset):
        eeg = recording["eeg"]
        n_samples = len(eeg)
        recording_gaps = []
        for channel in eeg.columns:
            starts, ends = true_runs(eeg[channel].isna().to_numpy())
            for start, end in zip(starts, ends):
                length = int(end - start + 1)
                recording_gaps.append(
                    {
                        "subject_id": recording["subject_id"],
                        "condition": recording["condition"],
                        "channel": channel,
                        "start_sample": int(start),
                        "end_sample": int(end),
                        "gap_length_samples": length,
                        "gap_duration_ms": length * 1000.0 / sampling_rate_hz,
                        "gap_category": gap_category(length, n_samples),
                    }
                )
        gap_rows.extend(recording_gaps)

        names = [gap["gap_category"] for gap in recording_gaps]
        partial_ms = [
            gap["gap_duration_ms"] for gap in recording_gaps if gap["gap_category"] != "Complete"
        ]
        n_missing = sum(gap["gap_length_samples"] for gap in recording_gaps)
        n_values = eeg.size
        summary_rows.append(
            {
                "subject_id": recording["subject_id"],
                "condition": recording["condition"],
                "n_gaps": len(partial_ms),
                **{f"n_{name.lower()}": names.count(name) for name in categories},
                "n_complete_channels": names.count("Complete"),
                "n_missing_samples": n_missing,
                "missing_percent": (100.0 * n_missing / n_values) if n_values else np.nan,
                "longest_partial_gap_ms": max(partial_ms, default=0.0),
            }
        )

    gap_summary = pd.DataFrame(summary_rows)
    gap_details = pd.DataFrame(gap_rows)

    labels = [
        f"{row.subject_id} {row.condition}" for row in gap_summary.itertuples(index=False)
    ]
    plot_style.apply()
    fig, ax = plt.subplots(figsize=plot_style.SIZE["gaps"])
    bottom = np.zeros(len(gap_summary))
    for category in categories:
        counts = gap_summary[f"n_{category.lower()}"].to_numpy()
        ax.bar(
            labels,
            counts,
            bottom=bottom,
            color=plot_style.GAP_CATEGORY_COLORS[category],
            edgecolor=plot_style.WHITE,
            linewidth=0.4,
            label=category,
            width=plot_style.BAR_WIDTH,
        )
        bottom = bottom + counts
    ax.set_xlabel("Recording")
    ax.set_ylabel("Number of gaps")
    ax.set_title("Missing EEG gaps by category")
    ax.legend(title="Gap category")
    plot_style.finish(fig)

    return gap_summary, gap_details, fig


# endregion

# region STEP 3 - RECONSTRUCT ELIGIBLE MISSING SAMPLES

# WHAT: Estimate missing samples in one recording using linear or PCHIP interpolation.
# WHY: Some short missing segments can be filled for exploratory analysis.
# INPUT: EEG DataFrame plus that recording's gap rows from Step 2.
# OUTPUT: (filled EEG copy, decision log, summary counts).
# RULES: One sample -> linear; 2-250 -> PCHIP; >250 or entire channel -> NaN.
# CAUTION: Medium-gap PCHIP is provisional; all imputation needs validation.
# NOTE: The log also keeps each gap's full length, so epoch quality can report
#       a gap that crosses an epoch edge at its original size.
def impute_recording(eeg, gaps, sampling_rate_hz=SAMPLING_RATE_HZ):
    leave_missing = {
        "Long": "long gap left missing",
        "Complete": "complete channel left missing",
    }
    fill_methods = {
        "Single": ("linear", "filled from the nearest observed samples"),
        "Short": ("pchip", "filled with PCHIP"),
        "Medium": ("provisional_pchip", "provisional PCHIP baseline"),
    }
    log_columns = [
        "subject_id", "condition", "channel", "start_sample", "end_sample",
        "gap_category", "action", "n_samples_filled", "reason",
        "gap_length_samples", "gap_duration_ms",
    ]

    filled = eeg.copy()
    subject_id, condition = gaps[["subject_id", "condition"]].iloc[0] if len(gaps) else ("", "")
    log_rows = []
    for channel, channel_gaps in gaps.groupby("channel", sort=False):
        observed = eeg[channel].to_numpy(dtype=float)
        values = observed.copy()
        known = np.flatnonzero(~np.isnan(observed))
        # Both methods use the original samples only, never earlier fills.
        if len(known) >= 2:
            pchip = PchipInterpolator(known, observed[known], extrapolate=False)

        for gap in channel_gaps.itertuples(index=False):
            start, end, category = int(gap.start_sample), int(gap.end_sample), gap.gap_category
            missing = np.arange(start, end + 1)
            action, n_filled = "skipped", 0

            if category in leave_missing:
                reason = leave_missing[category]
            elif not (len(known) and known[0] < start and known[-1] > end):
                reason = "no observed sample on both sides"
            elif category not in fill_methods:
                reason = "category was not recognized"
            else:
                if category == "Single":
                    estimated = np.interp(missing, known, observed[known])
                else:
                    estimated = pchip(missing)
                if np.all(np.isfinite(estimated)):
                    values[missing] = estimated
                    n_filled = len(missing)
                    action, reason = fill_methods[category]
                else:
                    reason = "interpolation was not finite"

            length = end - start + 1
            log_rows.append([
                subject_id, condition, channel, start, end, category, action, n_filled, reason,
                length, length * 1000.0 / sampling_rate_hz,
            ])
        filled[channel] = values

    log = pd.DataFrame(log_rows, columns=log_columns)
    filled_by = log.groupby("action")["n_samples_filled"].sum()
    summary = {
        "subject_id": subject_id,
        "condition": condition,
        "n_missing_original": int(eeg.isna().sum().sum()),
        "n_linear_samples": int(filled_by.get("linear", 0)),
        "n_pchip_samples": int(filled_by.get("pchip", 0) + filled_by.get("provisional_pchip", 0)),
        "n_missing_remaining": int(filled.isna().sum().sum()),
        "n_skipped_gaps": int((log["action"] == "skipped").sum()),
        "n_provisional_gaps": int((log["action"] == "provisional_pchip").sum()),
    }
    return filled, log, summary



# WHAT: Plot one short and one medium filled gap against the original signal.
# WHY: Visually inspect where interpolation added values and how they join.
# INPUT: Original EEG, imputed EEG, and imputation decision log.
# OUTPUT: One Matplotlib figure with two example panels.
# NOTE: A smooth-looking curve does not prove reconstruction accuracy.
def plot_imputation_example(original, imputed, gap_log):
    short_rows = gap_log[gap_log["action"] == "pchip"]
    medium_rows = gap_log[gap_log["action"] == "provisional_pchip"]
    if short_rows.empty or medium_rows.empty:
        raise ValueError("The gap log needs one filled short gap and one provisional medium gap.")

    shared_channels = sorted(
        set(short_rows["channel"]) & set(medium_rows["channel"]),
        key=channel_number,
    )
    if shared_channels:
        channel = shared_channels[0]
        short_gap = short_rows[short_rows["channel"] == channel].iloc[0]
        medium_gap = medium_rows[medium_rows["channel"] == channel].iloc[0]
    else:
        short_gap = short_rows.iloc[0]
        medium_gap = medium_rows.iloc[0]

    plot_style.apply()
    fig, axes = plt.subplots(2, 1, figsize=plot_style.SIZE["imputation"])
    for axis, gap, title in (
        (axes[0], short_gap, "Short gap, PCHIP"),
        (axes[1], medium_gap, "Medium gap, provisional PCHIP"),
    ):
        channel = gap["channel"]
        start = int(gap["start_sample"])
        end = int(gap["end_sample"])
        context = max(80, end - start + 1)
        left = max(0, start - context)
        right = min(len(original) - 1, end + context)
        samples = np.arange(left, right + 1)
        gap_samples = np.arange(start, end + 1)
        axis.plot(
            samples,
            original[channel].iloc[left:right + 1],
            color=plot_style.INK,
            linewidth=plot_style.LINE_WIDTH,
            label="Original",
        )
        axis.plot(
            gap_samples,
            imputed[channel].iloc[start:end + 1],
            color=plot_style.IMPUTED,
            linewidth=plot_style.LINE_WIDTH + 0.25,
            label="Reconstructed",
        )
        axis.axvspan(start, end, color=plot_style.IMPUTED, alpha=0.14, label="Filled samples")
        axis.set_title(f"{gap['subject_id']} {gap['condition']}, {channel}: {title}")
        axis.set_xlabel("Sample")
        axis.set_ylabel("EEG")
        axis.legend(loc="upper right")

    return plot_style.finish(fig, grid=None)


# endregion

# region STEP 4 - FILTER EEG SIGNALS (1-60 HZ)

# WHAT: Apply a Butterworth 1-60 Hz band-pass filter to finite EEG segments.
# WHY: Reduce slow baseline drift and activity above 60 Hz, while keeping 40-60 Hz.
# INPUT: A recording (usually from Step 3) and sampling frequency.
# OUTPUT: (new filtered EEG DataFrame, filtering/too-short segment counts).
# NOTE: A filter attenuates outside-band frequencies; it does not delete samples.
#       NaN gaps remain NaN, and filtering never crosses an unfilled gap.
def filter_design(sampling_rate_hz=SAMPLING_RATE_HZ):
    """Order-4 Butterworth 1-60 Hz band-pass and the shortest run it can filter."""
    sos = butter(4, [1, 60], btype="bandpass", fs=sampling_rate_hz, output="sos")
    # Same pad length sosfiltfilt uses. A shorter run cannot be filtered without inventing edges.
    n_sections = sos.shape[0]
    pad_length = 3 * (
        2 * n_sections + 1 - min(int(np.sum(sos[:, 2] == 0)), int(np.sum(sos[:, 5] == 0)))
    )
    return sos, pad_length


def filterable_mask(eeg, sampling_rate_hz=SAMPLING_RATE_HZ):
    """True where a sample lies in a finite run long enough for bandpass_recording."""
    _, pad_length = filter_design(sampling_rate_hz)
    mask = np.zeros(eeg.shape, dtype=bool)
    for index, channel in enumerate(eeg.columns):
        values = eeg[channel].to_numpy(dtype=float)
        for start, end in zip(*true_runs(np.isfinite(values))):
            if end - start + 1 > pad_length:
                mask[start:end + 1, index] = True
    return pd.DataFrame(mask, index=eeg.index, columns=eeg.columns)


def bandpass_recording(eeg, sampling_rate_hz=SAMPLING_RATE_HZ):
    sos, pad_length = filter_design(sampling_rate_hz)

    filtered = eeg.copy()
    n_filtered = 0
    n_too_short = 0
    for channel in eeg.columns:
        values = eeg[channel].to_numpy(dtype=float)
        output = values.copy()
        # Filter each finite run on its own, never across an unfilled NaN gap.
        for start, end in zip(*true_runs(np.isfinite(values))):
            segment = values[start:end + 1]
            if len(segment) <= pad_length:
                n_too_short += 1
                continue
            output[start:end + 1] = sosfiltfilt(sos, segment)
            n_filtered += 1
        filtered[channel] = output

    counts = {
        "n_segments_filtered": n_filtered,
        "n_segments_too_short": n_too_short,
    }
    return filtered, counts


# WHAT: Scroll through one channel over time, before and after the 1-60 Hz filter.
# WHY: Look along the whole recording instead of one fixed window.
# INPUT: Step 3 and Step 4 recordings, keyed like "014_Baseline".
# OUTPUT: A widget box: dropdowns, the plot, and a scroll bar under the plot.
# NOTE: For viewing only; no data is changed.
def signal_viewer(imputed_recordings, filtered_recordings, sampling_rate_hz=SAMPLING_RATE_HZ):
    import base64
    import io

    import ipywidgets as widgets
    from IPython.display import HTML, display

    recording = widgets.Dropdown(options=list(imputed_recordings), description="Recording")
    channel = widgets.Dropdown(description="Channel")
    window = widgets.Dropdown(options=[2, 5, 10, 30], value=5, description="Window (s)")
    scroll = widgets.FloatSlider(
        min=0,
        step=0.1,
        description="Time (s)",
        readout_format=".1f",
        layout=widgets.Layout(width="100%"),
    )
    plot = widgets.Output(layout=widgets.Layout(width="100%"))
    # While the channel list or scroll range is rebuilt, skip the in-between redraws.
    busy = [False]

    def draw():
        key, name, seconds = recording.value, channel.value, window.value
        imputed = imputed_recordings[key][name].to_numpy(dtype=float)
        filtered = filtered_recordings[key][name].to_numpy(dtype=float)
        low, high = np.nanpercentile(np.concatenate([imputed, filtered]), [0.5, 99.5])
        margin = 0.1 * (high - low) or 1.0
        first = int(scroll.value * sampling_rate_hz)
        last = min(len(imputed), first + int(seconds * sampling_rate_hz))
        time_seconds = np.arange(first, last) / sampling_rate_hz

        plot_style.apply()
        fig, axis = plt.subplots(figsize=(18, 8))
        axis.plot(
            time_seconds,
            imputed[first:last],
            color=plot_style.SIGNAL_BEFORE,
            linewidth=plot_style.LINE_WIDTH,
            label="After imputation",
        )
        axis.plot(
            time_seconds,
            filtered[first:last],
            color=plot_style.SIGNAL_AFTER,
            linewidth=plot_style.LINE_WIDTH,
            label="After 1–60 Hz filter",
        )
        axis.set_xlim(first / sampling_rate_hz, first / sampling_rate_hz + seconds)
        axis.set_ylim(low - margin, high + margin)
        axis.set_xlabel("Time (s)")
        axis.set_ylabel("EEG")
        axis.set_title(f"{key.replace('_', ' ')}, {name}")
        axis.legend(loc="upper right")
        plot_style.finish(fig, grid=None)
        image = io.BytesIO()
        fig.savefig(image, format="png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        encoded = base64.b64encode(image.getvalue()).decode("ascii")
        display(HTML(
            f'<img src="data:image/png;base64,{encoded}" '
            f'style="width:100%; height:auto; display:block;">'
        ))

    def refresh(*_):
        if busy[0]:
            return
        with plot:
            plot.clear_output(wait=True)
            draw()

    def update_controls(change=None):
        busy[0] = True
        if change is None or change["owner"] is recording:
            eeg = imputed_recordings[recording.value]
            names = [name for name in eeg.columns if eeg[name].notna().any()]
            previous = channel.value
            channel.options = names
            channel.value = previous if previous in names else names[0]
        duration = len(imputed_recordings[recording.value]) / sampling_rate_hz
        scroll.max = max(0.0, round(duration - window.value, 1))
        busy[0] = False
        refresh()

    recording.observe(update_controls, names="value")
    window.observe(update_controls, names="value")
    channel.observe(refresh, names="value")
    scroll.observe(refresh, names="value")
    update_controls()
    return widgets.VBox(
        [widgets.HBox([recording, channel, window]), plot, scroll],
        layout=widgets.Layout(width="100%"),
    )

# endregion


# region STEP 5 - SIGNAL ANALYSIS
# These settings are project choices. Change them here to rerun the metrics.
# 5-second epochs are the primary analysis; 10-second epochs are a comparison.
EPOCH_SECONDS = 5
EPOCH_CONFIGS = (5, 10)
# Experimental project rule kept as one sensitivity scenario. It is not a
# validated threshold and never makes a reconstructed epoch count as CLEAN.
MAX_IMPUTED_FRACTION = 0.05
# Exploratory acceptance scenarios for RECONSTRUCTED epochs, judged on the
# most reconstructed channel. 0.0 means CLEAN epochs only.
RECONSTRUCTION_SCENARIOS = (0.0, 0.01, 0.02, 0.05, 0.10)
QUALITY_CLASSES = ("CLEAN", "RECONSTRUCTED", "EXCLUDED")
FILL_ACTIONS = ("linear", "pchip", "provisional_pchip")
WELCH_NPERSEG = 1000
# A boundary belongs to the higher band. Gamma keeps 40 Hz, which is the filter edge.
FREQUENCY_BANDS = (
    ("Delta", 1, 4),
    ("Theta", 4, 8),
    ("Alpha", 8, 13),
    ("Beta", 13, 30),
    ("Gamma", 30, 40),
)
FANO_Z_THRESHOLD = 2.0
FANO_BIN_SECONDS = 0.008


def gap_fraction(gap_samples, epoch_seconds, sampling_rate_hz=SAMPLING_RATE_HZ):
    """Share of one epoch taken by a gap, e.g. 250 samples is 0.10 of 5 s at 500 Hz."""
    return gap_samples / (epoch_seconds * sampling_rate_hz)


def _gap_lookup(gap_log, channel, first, last):
    """Full length and action of the logged gap that covers samples first..last."""
    if gap_log is None or len(gap_log) == 0:
        return None
    rows = gap_log[
        (gap_log["channel"] == channel)
        & (gap_log["start_sample"] <= first)
        & (gap_log["end_sample"] >= last)
    ]
    if rows.empty:
        return None
    row = rows.iloc[0]
    return int(row["end_sample"] - row["start_sample"] + 1), row["action"]


def exclusion_kind(reason):
    """Exclusion reason without its sample count, for grouping."""
    for kind in ("incomplete window", "unresolved missing samples", "filter not applied"):
        if kind in reason:
            return kind
    return reason


def _full_gap_length(column_missing, first, last):
    """Length of the original NaN run through first..last, measured past the epoch edges."""
    start = first
    while start > 0 and column_missing[start - 1]:
        start -= 1
    end = last
    while end + 1 < len(column_missing) and column_missing[end + 1]:
        end += 1
    return end - start + 1


# PURPOSE: Describe the provenance of one candidate epoch and give it a class.
# METHOD: Reconstructed samples are original.isna() & imputed.notna(). Unresolved
#   samples are non-finite after filtering. Gaps are the runs of the original NaN
#   mask inside the epoch. A gap that crosses an epoch edge counts only its
#   in-epoch samples toward the fractions, and keeps its full length separately.
# CLASSES: EXCLUDED if the window is incomplete, has an unresolved sample, or
#   has a sample the filter could not process. Otherwise RECONSTRUCTED if any
#   sample was reconstructed, else CLEAN. RECONSTRUCTED is a provenance label,
#   not evidence that the reconstruction is accurate.
# INPUT: The Step 1, 3 and 4 tables, the Step 3 log, and the first sample.
# OUTPUT: (summary dict, per-channel table). Inputs are never modified.
def assess_epoch_quality(
    original,
    imputed,
    filtered,
    gap_log,
    start_sample,
    epoch_seconds=10,
    sampling_rate_hz=SAMPLING_RATE_HZ,
    filterable=None,
):
    epoch_samples = int(round(epoch_seconds * sampling_rate_hz))
    first = int(start_sample)
    stop = min(len(original), first + epoch_samples)
    kept = [channel for channel in original.columns if original[channel].notna().any()]
    if filterable is None:
        filterable = filterable_mask(imputed[kept], sampling_rate_hz)

    observed = original[kept].iloc[first:stop].notna().to_numpy()
    reconstructed = (
        original[kept].iloc[first:stop].isna() & imputed[kept].iloc[first:stop].notna()
    ).to_numpy()
    unresolved = ~np.isfinite(filtered[kept].iloc[first:stop].to_numpy(dtype=float))
    unfiltered = ~unresolved & ~filterable[kept].iloc[first:stop].to_numpy()

    channel_rows = []
    gaps = []
    for index, channel in enumerate(kept):
        column_missing = original[channel].isna().to_numpy()
        n_channel_gaps = 0
        longest_in_epoch = 0
        longest_full = 0
        for run_start, run_end in zip(*true_runs(~observed[:, index])):
            global_start, global_end = first + int(run_start), first + int(run_end)
            in_epoch = int(run_end - run_start + 1)
            found = _gap_lookup(gap_log, channel, global_start, global_end)
            if found is None:
                full = _full_gap_length(column_missing, global_start, global_end)
                action = "unlogged"
            else:
                full, action = found
            gaps.append({
                "channel": channel,
                "in_epoch": in_epoch,
                "full": full,
                "action": action,
                "reconstructed": bool(reconstructed[run_start:run_end + 1, index].all()),
            })
            n_channel_gaps += 1
            longest_in_epoch = max(longest_in_epoch, in_epoch)
            longest_full = max(longest_full, full)
        n_reconstructed = int(reconstructed[:, index].sum())
        n_unresolved = int(unresolved[:, index].sum())
        channel_rows.append({
            "channel": channel,
            "start_sample": first,
            "end_sample": stop - 1,
            "n_samples": stop - first,
            "n_original_samples": int(observed[:, index].sum()),
            "n_reconstructed_samples": n_reconstructed,
            "n_unresolved_missing_samples": n_unresolved,
            "reconstructed_fraction": n_reconstructed / epoch_samples,
            "unresolved_fraction": n_unresolved / epoch_samples,
            "n_gaps": n_channel_gaps,
            "longest_gap_in_epoch_samples": longest_in_epoch,
            "longest_gap_full_samples": longest_full,
        })
    per_channel = pd.DataFrame(channel_rows, columns=[
        "channel", "start_sample", "end_sample", "n_samples", "n_original_samples",
        "n_reconstructed_samples", "n_unresolved_missing_samples", "reconstructed_fraction",
        "unresolved_fraction", "n_gaps", "longest_gap_in_epoch_samples", "longest_gap_full_samples",
    ])

    n_reconstructed = int(reconstructed.sum())
    n_unresolved = int(unresolved.sum())
    n_unfiltered = int(unfiltered.sum())
    n_cells = epoch_samples * len(kept)
    reconstructed_gaps = [gap for gap in gaps if gap["reconstructed"]]
    longest_gap = max((gap["full"] for gap in gaps), default=0)
    longest_reconstructed = max((gap["full"] for gap in reconstructed_gaps), default=0)
    if per_channel.empty:
        worst_fraction, worst_channel = 0.0, "None"
    else:
        worst = per_channel["reconstructed_fraction"].idxmax()
        worst_fraction = float(per_channel.loc[worst, "reconstructed_fraction"])
        worst_channel = per_channel.loc[worst, "channel"] if worst_fraction > 0 else "None"

    if stop - first < epoch_samples:
        quality_class = "EXCLUDED"
        reason = f"incomplete window ({stop - first} of {epoch_samples} samples)"
    elif not kept:
        quality_class = "EXCLUDED"
        reason = "no channel has recorded samples"
    elif n_unresolved:
        quality_class = "EXCLUDED"
        reason = f"{n_unresolved} unresolved missing samples"
    elif n_unfiltered:
        quality_class = "EXCLUDED"
        reason = f"filter not applied to {n_unfiltered} samples"
    elif n_reconstructed:
        quality_class = "RECONSTRUCTED"
        reason = "None"
    else:
        quality_class = "CLEAN"
        reason = "None"

    summary = {
        "epoch_seconds": epoch_seconds,
        "epoch_samples": epoch_samples,
        "start_sample": first,
        "end_sample": stop - 1,
        "n_channels": len(kept),
        "channels_used": ", ".join(kept),
        "channels_excluded": ", ".join(c for c in original.columns if c not in kept) or "None",
        "n_original_samples": int(observed.sum()),
        "n_reconstructed_samples": n_reconstructed,
        "reconstructed_fraction": n_reconstructed / n_cells if n_cells else 0.0,
        "max_channel_reconstructed_fraction": worst_fraction,
        "worst_channel": worst_channel,
        "n_unresolved_missing_samples": n_unresolved,
        "n_unfiltered_samples": n_unfiltered,
        "n_gaps": len(gaps),
        "n_reconstructed_gaps": len(reconstructed_gaps),
        "longest_gap_samples": longest_gap,
        "longest_gap_ms": longest_gap * 1000.0 / sampling_rate_hz,
        "longest_reconstructed_gap_samples": longest_reconstructed,
        "longest_reconstructed_gap_ms": longest_reconstructed * 1000.0 / sampling_rate_hz,
        "reconstruction_methods": ", ".join(sorted(
            {gap["action"] for gap in reconstructed_gaps if gap["action"] in FILL_ACTIONS}
        )) or "None",
        "quality_class": quality_class,
        "primary_eligible": quality_class == "CLEAN",
        "secondary_eligible": quality_class == "RECONSTRUCTED",
        "exclusion_reason": reason,
    }
    return summary, per_channel


# PURPOSE: Cut a recording into candidate epochs and sort them by quality.
# METHOD: A fixed grid of non-overlapping windows from sample 0. Every window,
#   including the final partial one, is assessed with assess_epoch_quality.
#   Windows never join samples across a gap.
# INPUT: The original recording, the Step 3 copy, the Step 4 copy, labels, and
#   the Step 3 log.
# OUTPUT: (report row, primary CLEAN epochs, secondary RECONSTRUCTED epochs,
#   quality table for every window, per-channel quality table). Each epoch keeps
#   subject_id, condition, start_sample and data (filtered samples of the kept
#   channels), plus its quality labels.
# LIMITATIONS: READY means every complete window is CLEAN, PARTIAL that some are,
#   NOT READY that none are. 5% (MAX_IMPUTED_FRACTION) is not used here.
def prepare_recording(
    original,
    imputed,
    filtered,
    subject_id,
    condition,
    sampling_rate_hz=SAMPLING_RATE_HZ,
    epoch_seconds=EPOCH_SECONDS,
    gap_log=None,
):
    n_samples = len(original)
    epoch_length = int(round(epoch_seconds * sampling_rate_hz))
    kept = [channel for channel in original.columns if original[channel].notna().any()]
    excluded = [channel for channel in original.columns if channel not in kept]
    filterable = filterable_mask(imputed[kept], sampling_rate_hz)

    quality_rows = []
    channel_frames = []
    primary = []
    secondary = []
    for first in range(0, n_samples, epoch_length):
        summary, per_channel = assess_epoch_quality(
            original, imputed, filtered, gap_log, first,
            epoch_seconds=epoch_seconds, sampling_rate_hz=sampling_rate_hz, filterable=filterable,
        )
        labels = {"subject_id": subject_id, "condition": condition}
        quality_rows.append({**labels, **summary})
        channel_frames.append(per_channel.assign(
            subject_id=subject_id, condition=condition, epoch_seconds=epoch_seconds,
            quality_class=summary["quality_class"],
        ))
        if summary["quality_class"] == "EXCLUDED":
            continue
        epoch = {
            **labels,
            "start_sample": first,
            "data": filtered.iloc[first:first + epoch_length][kept].reset_index(drop=True),
            "quality_class": summary["quality_class"],
            "epoch_seconds": epoch_seconds,
            "reconstructed_fraction": summary["reconstructed_fraction"],
            "max_channel_reconstructed_fraction": summary["max_channel_reconstructed_fraction"],
            "longest_gap_samples": summary["longest_gap_samples"],
            "longest_reconstructed_gap_samples": summary["longest_reconstructed_gap_samples"],
        }
        (primary if summary["quality_class"] == "CLEAN" else secondary).append(epoch)

    quality = pd.DataFrame(quality_rows)
    channel_quality = pd.concat(channel_frames, ignore_index=True) if channel_frames else pd.DataFrame()
    complete = quality[quality["end_sample"] - quality["start_sample"] + 1 == epoch_length]
    excluded_rows = quality[quality["quality_class"] == "EXCLUDED"]
    reasons = []
    if len(secondary):
        reasons.append(f"{len(secondary)} epochs contain reconstructed samples (secondary only)")
    for reason, count in excluded_rows["exclusion_reason"].map(exclusion_kind).value_counts().items():
        reasons.append(f"{count} excluded: {reason}")

    n_cells = original.size
    report = {
        "subject_id": subject_id,
        "condition": condition,
        "duration_seconds": n_samples / sampling_rate_hz,
        "channels_used": ", ".join(kept),
        "channels_excluded": ", ".join(excluded) if excluded else "None",
        "original_missing_percent": 100 * original.isna().sum().sum() / n_cells,
        "imputed_percent": 100 * (original.isna() & imputed.notna()).sum().sum() / n_cells,
        "remaining_missing_percent": 100 * filtered.isna().sum().sum() / filtered.size,
        "epoch_seconds": epoch_seconds,
        "n_candidate_windows": len(quality),
        "n_clean": len(primary),
        "n_reconstructed": len(secondary),
        "n_excluded": len(excluded_rows),
        "clean_seconds": len(primary) * epoch_seconds,
        "reconstructed_seconds": len(secondary) * epoch_seconds,
        "n_usable_epochs": len(primary),
        "n_excluded_epochs": len(excluded_rows),
        "exclusion_reason": "; ".join(reasons) if reasons else "None",
        "status": "NOT READY",
    }
    if not kept:
        report["exclusion_reason"] = "No channel has any recorded samples"
    elif len(primary) and len(primary) == len(complete):
        report["status"] = "READY"
    elif len(primary):
        report["status"] = "PARTIAL"
    else:
        report["exclusion_reason"] = "No CLEAN epoch; " + report["exclusion_reason"]
    return report, primary, secondary, quality, channel_quality


def matched_channels(reports):
    """Per subject, the channels used in every condition, in channel order."""
    matched = {}
    for subject_id, rows in pd.DataFrame(reports).groupby("subject_id"):
        sets = [set(text.split(", ")) for text in rows["channels_used"] if text]
        shared = set.intersection(*sets) if sets else set()
        matched[subject_id] = sorted(shared, key=channel_number)
    return matched


def restrict_channels(epochs, channels):
    """Copies of the epochs that keep only the given channels, in that order."""
    restricted = []
    for epoch in epochs:
        wanted = channels[epoch["subject_id"]] if isinstance(channels, dict) else channels
        keep = [channel for channel in wanted if channel in epoch["data"].columns]
        restricted.append({**epoch, "data": epoch["data"][keep].copy()})
    return restricted


def scenario_epochs(primary, secondary, max_fraction):
    """CLEAN epochs plus RECONSTRUCTED epochs whose worst channel is at or under max_fraction."""
    accepted = [
        epoch for epoch in secondary
        if epoch["max_channel_reconstructed_fraction"] <= max_fraction + 1e-12
    ]
    return list(primary) + accepted


def scenario_label(max_fraction):
    if max_fraction == 0:
        return "0% (CLEAN only)"
    label = f"{max_fraction:.0%}"
    return label + " (experimental project rule)" if max_fraction == MAX_IMPUTED_FRACTION else label


# PURPOSE: Count what each exploratory acceptance scenario would admit.
# INPUT: The quality tables of every recording and epoch length, concatenated.
# OUTPUT: One row per subject, condition, epoch length and scenario. EXCLUDED
#   windows are never eligible, whatever the threshold.
def scenario_summary(quality, thresholds=RECONSTRUCTION_SCENARIOS):
    rows = []
    groups = quality.groupby(["subject_id", "condition", "epoch_seconds"], sort=False)
    for (subject_id, condition, epoch_seconds), windows in groups:
        for threshold in thresholds:
            eligible = windows[
                (windows["quality_class"] == "CLEAN")
                | (
                    (windows["quality_class"] == "RECONSTRUCTED")
                    & (windows["max_channel_reconstructed_fraction"] <= threshold + 1e-12)
                )
            ]
            reconstructed = eligible[eligible["quality_class"] == "RECONSTRUCTED"]
            rows.append({
                "subject_id": subject_id,
                "condition": condition,
                "epoch_seconds": epoch_seconds,
                "max_reconstructed_fraction": threshold,
                "scenario": scenario_label(threshold),
                "n_eligible": len(eligible),
                "n_clean": int((eligible["quality_class"] == "CLEAN").sum()),
                "n_reconstructed": len(reconstructed),
                "n_excluded_never_eligible": int((windows["quality_class"] == "EXCLUDED").sum()),
                "retained_seconds": len(eligible) * epoch_seconds,
                "mean_reconstructed_fraction": eligible["reconstructed_fraction"].mean() if len(eligible) else np.nan,
                "median_reconstructed_fraction": eligible["reconstructed_fraction"].median() if len(eligible) else np.nan,
                "max_channel_reconstructed_fraction": eligible["max_channel_reconstructed_fraction"].max() if len(eligible) else np.nan,
                "longest_reconstructed_gap_ms": reconstructed["longest_reconstructed_gap_ms"].max() if len(reconstructed) else 0.0,
            })
    return pd.DataFrame(rows)


def epoch_labels(epoch):
    """Provenance columns copied into every metric row."""
    return {
        "quality_class": epoch.get("quality_class", "UNASSESSED"),
        "epoch_seconds": epoch.get("epoch_seconds", np.nan),
    }


# PURPOSE: Measure how much signal power sits in each EEG frequency band.
# METHOD: Welch's method on every channel and every accepted epoch. Absolute
#   power is the area under that band. Relative power divides by the sum of
#   the five band areas. Results stay at epoch level so the notebook can average them.
# INPUT: Epochs from prepare_recording.
# OUTPUT: band_power rows and the matching power spectra from 1 to 40 Hz.
# PARAMETERS: fs=500, nperseg=1000 (0.5 Hz bins). Overlap is SciPy's default,
#   half of nperseg. Bands are delta 1-4, theta 4-8, alpha 8-13, beta 13-30,
#   gamma 30-40 Hz. A shared boundary goes to the higher band, and 40 Hz stays in gamma.
# LIMITATIONS: This is power, not a consciousness score. The 1 Hz and 40 Hz
#   filter edges still shape the spectrum.
def welch_band_power(epochs, sampling_rate_hz=SAMPLING_RATE_HZ, nperseg=WELCH_NPERSEG):
    band_rows = []
    spectrum_rows = []
    for epoch in epochs:
        for channel in epoch["data"].columns:
            values = epoch["data"][channel].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                continue
            frequencies, power = welch(values, fs=sampling_rate_hz, nperseg=nperseg)
            in_range = (frequencies >= 1) & (frequencies <= 40)
            for frequency, value in zip(frequencies[in_range], power[in_range]):
                spectrum_rows.append({
                    "subject_id": epoch["subject_id"],
                    "condition": epoch["condition"],
                    "start_sample": epoch["start_sample"],
                    "channel": channel,
                    "frequency": float(frequency),
                    "power": float(value),
                    **epoch_labels(epoch),
                })
            absolute = {}
            for name, low, high in FREQUENCY_BANDS:
                below_high = frequencies <= high if name == "Gamma" else frequencies < high
                selected = (frequencies >= low) & below_high
                absolute[name] = float(np.trapezoid(power[selected], frequencies[selected]))
            total = sum(absolute.values())
            for name, value in absolute.items():
                band_rows.append({
                    "subject_id": epoch["subject_id"],
                    "condition": epoch["condition"],
                    "start_sample": epoch["start_sample"],
                    "channel": channel,
                    "band": name,
                    "absolute_power": value,
                    "relative_power": value / total if total > 0 else np.nan,
                    **epoch_labels(epoch),
                })
    band_columns = [
        "subject_id", "condition", "start_sample", "channel", "band",
        "absolute_power", "relative_power", "quality_class", "epoch_seconds",
    ]
    spectrum_columns = [
        "subject_id", "condition", "start_sample", "channel", "frequency", "power",
        "quality_class", "epoch_seconds",
    ]
    return (
        pd.DataFrame(band_rows, columns=band_columns),
        pd.DataFrame(spectrum_rows, columns=spectrum_columns),
    )


# PURPOSE: Estimate how steeply power falls as frequency rises.
# METHOD: Average the Welch spectrum across epochs within each channel, then
#   fit specparam in fixed aperiodic mode. The exponent is positive: a larger
#   value is a steeper fall in log-log space. The same spectrum is fit on
#   1-40 Hz, 1-20 Hz, and 20-40 Hz.
# INPUT: The spectrum table returned by welch_band_power.
# OUTPUT: One exponent per subject, condition, channel, and frequency range,
#   plus the 1-40 Hz aperiodic curve used for the log-log figure.
# PARAMETERS: specparam aperiodic_mode="fixed". Peak limits are only there so
#   the aperiodic fit is not pulled toward a narrow peak.
# LIMITATIONS: This is not a consciousness measure. The 1 Hz filter edge can
#   bend the low end of the fit. 20 Hz is included in both split ranges.
#   Spectra with different quality_class or epoch_seconds are fit separately,
#   so CLEAN and RECONSTRUCTED epochs are never pooled.
def spectral_exponent(spectra):
    from specparam import SpectralModel

    labels = [name for name in ("quality_class", "epoch_seconds") if name in spectra.columns]
    keys = ["subject_id", "condition", *labels, "channel"]
    empty_fit = pd.DataFrame(columns=[*keys, "frequency_range", "exponent", "r_squared"])
    empty_curve = pd.DataFrame(columns=[*keys, "frequency", "mean_power", "aperiodic_power"])
    if spectra.empty:
        return empty_fit, empty_curve

    averaged = (
        spectra.groupby([*keys, "frequency"], as_index=False, dropna=False)["power"]
        .mean()
        .rename(columns={"power": "mean_power"})
    )
    fit_rows = []
    curve_rows = []
    ranges = (("1-40 Hz", 1, 40), ("1-20 Hz", 1, 20), ("20-40 Hz", 20, 40))
    for group, channel_spectrum in averaged.groupby(keys, dropna=False):
        identity = dict(zip(keys, group))
        frequencies = channel_spectrum["frequency"].to_numpy(dtype=float)
        power = channel_spectrum["mean_power"].to_numpy(dtype=float)
        for label, low, high in ranges:
            selected = (frequencies >= low) & (frequencies <= high)
            exponent = np.nan
            r_squared = np.nan
            offset = np.nan
            if selected.sum() >= 4 and np.all(power[selected] > 0):
                model = SpectralModel(
                    aperiodic_mode="fixed",
                    verbose=False,
                    peak_width_limits=[1, 6],
                    min_peak_height=0.05,
                    max_n_peaks=6,
                )
                try:
                    model.fit(frequencies[selected], power[selected], freq_range=[low, high])
                    if model.results.has_model:
                        exponent = float(model.get_params("aperiodic", "exponent"))
                        offset = float(model.get_params("aperiodic", "offset"))
                        r_squared = float(model.to_df()["gof_rsquared"])
                except Exception:
                    exponent = np.nan
            fit_rows.append({
                **identity,
                "frequency_range": label,
                "exponent": exponent,
                "r_squared": r_squared,
            })
            if label == "1-40 Hz" and np.isfinite(exponent):
                fitted = 10 ** (offset - exponent * np.log10(frequencies[selected]))
                for frequency, observed, predicted in zip(frequencies[selected], power[selected], fitted):
                    curve_rows.append({
                        **identity,
                        "frequency": float(frequency),
                        "mean_power": float(observed),
                        "aperiodic_power": float(predicted),
                    })
    return (
        pd.DataFrame(fit_rows, columns=empty_fit.columns),
        pd.DataFrame(curve_rows, columns=empty_curve.columns),
    )


# PURPOSE: Measure how regular or varied a channel is inside one epoch.
# METHOD: Mark each sample above that epoch's own mean as 1 and the rest as 0,
#   then compute normalized Lempel-Ziv complexity with antropy. Normalization
#   divides by n / log2(n). Epoch values are returned separately so they can
#   be averaged within a recording.
# INPUT: Epochs from prepare_recording.
# OUTPUT: One complexity value per subject, condition, epoch, and channel.
# PARAMETERS: Binarization at the epoch mean. antropy normalize=True.
# LIMITATIONS: This is not PCI and it is not a consciousness measure. The
#   mean threshold is a project choice.
def lempel_ziv_complexity(epochs):
    from antropy import lziv_complexity

    rows = []
    for epoch in epochs:
        for channel in epoch["data"].columns:
            values = epoch["data"][channel].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                continue
            binary = (values > values.mean()).astype(int)
            rows.append({
                "subject_id": epoch["subject_id"],
                "condition": epoch["condition"],
                "start_sample": epoch["start_sample"],
                "channel": channel,
                "lzc": float(lziv_complexity(binary, normalize=True)),
                **epoch_labels(epoch),
            })
    return pd.DataFrame(rows, columns=[
        "subject_id", "condition", "start_sample", "channel", "lzc", "quality_class", "epoch_seconds",
    ])


# PURPOSE: Describe how evenly large excursions are spread across an epoch.
# METHOD: Z-score each channel inside the epoch. An event starts when the
#   absolute z-score crosses 2; later samples in the same excursion are not
#   counted again. Event starts are summed across channels in 8 ms bins.
#   The Fano factor is the variance of those bin counts divided by their mean.
# INPUT: Epochs from prepare_recording.
# OUTPUT: One Fano factor per epoch, and the bin counts used to draw the trace.
# PARAMETERS: threshold=2 standard deviations and bin_seconds=0.008 (4 samples
#   at 500 Hz). Variance uses the population formula, divide by the number of bins.
# LIMITATIONS: The absolute-value rule is this project's choice. It follows the
#   idea of counting events in Maschke et al. (2024), and it is not the
#   variance of the raw EEG. The result is NaN when an epoch has no events.
#   An epoch with any non-finite channel is rejected, not computed on fewer
#   channels, so every value comes from synchronized, complete data.
def fano_factor(
    epochs,
    sampling_rate_hz=SAMPLING_RATE_HZ,
    threshold=FANO_Z_THRESHOLD,
    bin_seconds=FANO_BIN_SECONDS,
):
    bin_size = max(1, int(round(bin_seconds * sampling_rate_hz)))
    summary_rows = []
    count_rows = []
    for epoch in epochs:
        data = epoch["data"].to_numpy(dtype=float)
        if data.size == 0 or not np.isfinite(data).all():
            continue
        channels = list(data.T)
        n_bins = len(channels[0]) // bin_size
        counts = np.zeros(n_bins)
        for values in channels:
            centered = values - values.mean()
            scale = centered.std()
            if scale == 0:
                continue
            above = np.abs(centered / scale) >= threshold
            starts = above.copy()
            starts[1:] &= ~above[:-1]
            counts += starts[:n_bins * bin_size].reshape(n_bins, bin_size).sum(axis=1)
        mean_count = float(counts.mean())
        factor = np.nan if mean_count == 0 else float(counts.var() / mean_count)
        summary_rows.append({
            "subject_id": epoch["subject_id"],
            "condition": epoch["condition"],
            "start_sample": epoch["start_sample"],
            "mean_event_count": mean_count,
            "fano_factor": factor,
            "n_channels": len(channels),
            **epoch_labels(epoch),
        })
        for index, count in enumerate(counts):
            count_rows.append({
                "subject_id": epoch["subject_id"],
                "condition": epoch["condition"],
                "start_sample": epoch["start_sample"],
                "time_seconds": index * bin_size / sampling_rate_hz,
                "event_count": int(count),
                **epoch_labels(epoch),
            })
    return (
        pd.DataFrame(summary_rows, columns=[
            "subject_id", "condition", "start_sample", "mean_event_count", "fano_factor",
            "n_channels", "quality_class", "epoch_seconds",
        ]),
        pd.DataFrame(count_rows, columns=[
            "subject_id", "condition", "start_sample", "time_seconds", "event_count",
            "quality_class", "epoch_seconds",
        ]),
    )


def recording_order(pairs):
    """(subject_id, condition) pairs sorted by subject, then Baseline, IFT, Cut."""
    return sorted(
        set(pairs),
        key=lambda pair: (pair[0], CONDITION_ORDER.get(pair[1], len(CONDITION_ORDER))),
    )


# PURPOSE: One comparable row of metrics per recording for a chosen epoch set.
# METHOD: The same Welch, specparam, LZC and Fano functions as the primary
#   analysis. The spectral fit is labeled with set_label so this set is never
#   pooled with another. Values are means over channels and epochs.
# INPUT: Epochs (any mix), a set label, the recordings to report, epoch length.
# OUTPUT: One row per recording. A recording with no epochs gets NaN metrics and
#   the status "NOT READY: no eligible epochs".
# NOTE: Epochs from one recording are not independent subjects.
def summarize_epoch_set(epochs, set_label, recordings, epoch_seconds, sampling_rate_hz=SAMPLING_RATE_HZ):
    band_names = [name for name, _, _ in FREQUENCY_BANDS]
    metric_columns = [
        *[f"abs_{name}" for name in band_names],
        *[f"rel_{name}" for name in band_names],
        "exponent_1_40", "lzc", "fano_factor",
    ]
    if epochs:
        bands, spectra = welch_band_power(epochs, sampling_rate_hz)
        fit, _ = spectral_exponent(spectra.assign(quality_class=set_label))
        fit = fit[fit["frequency_range"] == "1-40 Hz"]
        lzc = lempel_ziv_complexity(epochs)
        fano, _ = fano_factor(epochs, sampling_rate_hz)

    rows = []
    for subject_id, condition in recordings:
        chosen = [
            epoch for epoch in epochs
            if epoch["subject_id"] == subject_id and epoch["condition"] == condition
        ]
        row = {
            "set": set_label,
            "epoch_seconds": epoch_seconds,
            "subject_id": subject_id,
            "condition": condition,
            "n_epochs": len(chosen),
        }
        if not chosen:
            row.update({
                "status": "NOT READY: no eligible epochs",
                "n_channels": 0,
                "retained_seconds": 0.0,
                "mean_reconstructed_fraction": np.nan,
                "median_reconstructed_fraction": np.nan,
                "longest_reconstructed_gap_ms": np.nan,
                **{column: np.nan for column in metric_columns},
            })
            rows.append(row)
            continue

        channel_sets = {tuple(epoch["data"].columns) for epoch in chosen}
        fractions = [epoch.get("reconstructed_fraction", 0.0) for epoch in chosen]
        longest = max(epoch.get("longest_reconstructed_gap_samples", 0) for epoch in chosen)
        mine = lambda table: table[(table["subject_id"] == subject_id) & (table["condition"] == condition)]
        band_means = mine(bands).groupby("band")[["absolute_power", "relative_power"]].mean()
        row.update({
            "status": "OK" if len(channel_sets) == 1 else "OK (channel sets differ between epochs)",
            "n_channels": len(next(iter(channel_sets))),
            "retained_seconds": len(chosen) * epoch_seconds,
            "mean_reconstructed_fraction": float(np.mean(fractions)),
            "median_reconstructed_fraction": float(np.median(fractions)),
            "longest_reconstructed_gap_ms": longest * 1000.0 / sampling_rate_hz,
            **{f"abs_{name}": band_means.loc[name, "absolute_power"] for name in band_names},
            **{f"rel_{name}": band_means.loc[name, "relative_power"] for name in band_names},
            "exponent_1_40": mine(fit)["exponent"].mean(),
            "lzc": mine(lzc)["lzc"].mean(),
            "fano_factor": mine(fano)["fano_factor"].mean(),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def scenario_metrics(primary, secondary, recordings, epoch_seconds, thresholds=RECONSTRUCTION_SCENARIOS):
    """summarize_epoch_set for every exploratory reconstructed-fraction scenario."""
    tables = []
    for threshold in thresholds:
        chosen = scenario_epochs(primary, secondary, threshold)
        table = summarize_epoch_set(chosen, scenario_label(threshold), recordings, epoch_seconds)
        tables.append(table.assign(max_reconstructed_fraction=threshold))
    return pd.concat(tables, ignore_index=True)


def _recording_labels(pairs):
    return [f"{subject_id} {condition}" for subject_id, condition in pairs]


# WHAT: Figure A. Counts of CLEAN, RECONSTRUCTED and EXCLUDED windows per recording.
# INPUT: The concatenated quality table (all recordings, both epoch lengths).
def plot_quality_distribution(quality):
    configs = sorted(quality["epoch_seconds"].unique())
    pairs = recording_order(zip(quality["subject_id"], quality["condition"]))
    plot_style.apply()
    fig, axes = plt.subplots(1, len(configs), figsize=plot_style.SIZE["quality"], squeeze=False)
    for axis, seconds in zip(axes[0], configs):
        part = quality[quality["epoch_seconds"] == seconds]
        bottom = np.zeros(len(pairs))
        for quality_class in QUALITY_CLASSES:
            counts = np.array([
                ((part["subject_id"] == s) & (part["condition"] == c) & (part["quality_class"] == quality_class)).sum()
                for s, c in pairs
            ])
            axis.bar(
                _recording_labels(pairs), counts, bottom=bottom, width=plot_style.BAR_WIDTH,
                color=plot_style.QUALITY_COLORS[quality_class], edgecolor=plot_style.WHITE,
                linewidth=0.4, label=quality_class,
            )
            bottom += counts
        axis.set_title(f"{seconds:g}-second windows")
        axis.set_ylabel("Candidate windows")
        axis.tick_params(axis="x", rotation=35)
    axes[0][0].legend(title="Quality class")
    fig.suptitle("Figure A. Epoch quality by recording")
    return plot_style.finish(fig)


# WHAT: Figure B. Reconstructed share of each window that has any reconstruction.
# INPUT: The concatenated quality table. Windows with no reconstruction are counted
#   in the panel note, not drawn.
def plot_reconstruction_fraction(quality):
    configs = sorted(quality["epoch_seconds"].unique())
    complete = quality[quality["end_sample"] - quality["start_sample"] + 1 == quality["epoch_samples"]]
    columns = (
        ("reconstructed_fraction", "Whole epoch (all channels)"),
        ("max_channel_reconstructed_fraction", "Most reconstructed channel"),
    )
    plot_style.apply()
    fig, axes = plt.subplots(1, 2, figsize=plot_style.SIZE["quality"], sharey=False)
    rng = np.random.default_rng(0)
    for axis, (column, title) in zip(axes, columns):
        for position, seconds in enumerate(configs):
            part = complete[(complete["epoch_seconds"] == seconds) & (complete["n_reconstructed_samples"] > 0)]
            values = 100 * part[column].to_numpy()
            colors = [plot_style.QUALITY_COLORS[name] for name in part["quality_class"]]
            jitter = rng.uniform(-0.15, 0.15, len(values))
            axis.scatter(position + jitter, values, s=14, c=colors, alpha=0.85, linewidths=0)
            if len(values):
                axis.boxplot(
                    values, positions=[position], widths=0.45, showfliers=False,
                    medianprops={"color": plot_style.INK}, boxprops={"color": plot_style.MUTED},
                    whiskerprops={"color": plot_style.MUTED}, capprops={"color": plot_style.MUTED},
                )
            n_zero = int(((complete["epoch_seconds"] == seconds) & (complete["n_reconstructed_samples"] == 0)).sum())
            axis.annotate(
                f"{len(values)} windows with reconstruction\n{n_zero} with none",
                (position, 0), xytext=(0, -38), textcoords="offset points",
                ha="center", va="top", fontsize=plot_style.ANNOTATION_SIZE + 1, color=plot_style.MUTED,
            )
        axis.set_xticks(range(len(configs)), [f"{seconds:g} s" for seconds in configs])
        axis.set_ylabel("Reconstructed samples (%)")
        axis.set_title(title)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=plot_style.QUALITY_COLORS[name], label=name)
        for name in ("RECONSTRUCTED", "EXCLUDED")
    ]
    axes[1].legend(handles=handles, title="Quality class")
    fig.suptitle("Figure B. Reconstructed share of windows, 5 s vs 10 s")
    fig = plot_style.finish(fig)
    fig.subplots_adjust(bottom=0.24)
    return fig


# WHAT: Figure C. Longest original gap against reconstructed share, per window.
# NOTE: The gap length is the full original gap, even if it crosses the window edge.
def plot_gap_vs_quality(quality):
    configs = sorted(quality["epoch_seconds"].unique())
    complete = quality[quality["end_sample"] - quality["start_sample"] + 1 == quality["epoch_samples"]]
    plot_style.apply()
    fig, axes = plt.subplots(1, len(configs), figsize=plot_style.SIZE["quality"], sharex=True, squeeze=False)
    for axis, seconds in zip(axes[0], configs):
        part = complete[complete["epoch_seconds"] == seconds]
        for quality_class in QUALITY_CLASSES:
            subset = part[part["quality_class"] == quality_class]
            axis.scatter(
                subset["longest_gap_ms"], 100 * subset["reconstructed_fraction"], s=18, alpha=0.8,
                color=plot_style.QUALITY_COLORS[quality_class], linewidths=0,
                label=f"{quality_class} ({len(subset)})",
            )
        axis.axvline(GAP_MEDIUM_MAX * 1000.0 / SAMPLING_RATE_HZ, color=plot_style.MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
        axis.set_title(f"{seconds:g}-second windows")
        axis.set_xlabel("Longest original gap in window (ms)")
        axis.set_ylabel("Reconstructed samples, whole epoch (%)")
        axis.legend()
    fig.suptitle("Figure C. Gap duration vs reconstructed share (dashed line: 500 ms fill limit)")
    return plot_style.finish(fig)


# WHAT: Figure D. Mean Welch PSD of CLEAN and RECONSTRUCTED epochs, per recording.
# NOTE: Descriptive only. The two lines come from different epochs of the same
#   recording, so the difference does not isolate the effect of reconstruction.
def plot_clean_vs_reconstructed_spectra(clean_spectra, reconstructed_spectra):
    pairs = recording_order(
        set(zip(clean_spectra["subject_id"], clean_spectra["condition"]))
        & set(zip(reconstructed_spectra["subject_id"], reconstructed_spectra["condition"]))
    )
    plot_style.apply()
    if not pairs:
        fig, axis = plt.subplots(figsize=plot_style.SIZE["signal"])
        axis.text(0.5, 0.5, "No recording has both CLEAN and RECONSTRUCTED epochs", ha="center", va="center")
        axis.set_axis_off()
        return fig
    fig, axes = plt.subplots(1, len(pairs), figsize=plot_style.SIZE["quality"], sharey=True, squeeze=False)
    for axis, (subject_id, condition) in zip(axes[0], pairs):
        for label, table in (("CLEAN", clean_spectra), ("RECONSTRUCTED", reconstructed_spectra)):
            part = table[(table["subject_id"] == subject_id) & (table["condition"] == condition)]
            mean = part.groupby("frequency")["power"].mean()
            n_epochs = part["start_sample"].nunique()
            axis.semilogy(
                mean.index, mean.to_numpy(), color=plot_style.QUALITY_COLORS[label],
                linewidth=plot_style.LINE_WIDTH, label=f"{label} ({n_epochs} epochs)",
            )
        axis.set_xlim(1, 40)
        axis.set_xlabel("Frequency (Hz)")
        axis.set_title(f"{subject_id} {condition}")
        axis.legend()
    axes[0][0].set_ylabel("Power")
    fig.suptitle("Figure D. CLEAN vs RECONSTRUCTED spectra (descriptive: different epochs, not a matched comparison)")
    return plot_style.finish(fig)


# WHAT: Figure E. How the metrics move as RECONSTRUCTED epochs are admitted.
# INPUT: The table from scenario_metrics. Exploratory scenarios, not conclusions.
def plot_metric_sensitivity(metrics):
    panels = (
        ("rel_Alpha", "Relative alpha"),
        ("rel_Delta", "Relative delta"),
        ("exponent_1_40", "Exponent, 1-40 Hz"),
        ("lzc", "Normalized LZC"),
        ("fano_factor", "Fano factor"),
    )
    pairs = recording_order(zip(metrics["subject_id"], metrics["condition"]))
    plot_style.apply()
    fig, axes = plt.subplots(1, len(panels), figsize=plot_style.SIZE["sensitivity"])
    for axis, (column, title) in zip(axes, panels):
        for subject_id, condition in pairs:
            part = metrics[(metrics["subject_id"] == subject_id) & (metrics["condition"] == condition)]
            part = part.sort_values("max_reconstructed_fraction")
            axis.plot(
                100 * part["max_reconstructed_fraction"], part[column], marker="o", markersize=3,
                color=plot_style.CONDITION_COLORS[condition], linewidth=plot_style.THIN_LINE,
                linestyle="-" if subject_id == "014" else (0, (4, 2)),
                label=f"{subject_id} {condition}",
            )
        axis.set_title(title)
        axis.set_xlabel("Max reconstructed share\nper channel (%)")
        axis.set_xticks([100 * value for value in RECONSTRUCTION_SCENARIOS])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Figure E. Metric sensitivity to admitting RECONSTRUCTED epochs (0% = CLEAN only)")
    fig = plot_style.finish(fig)
    fig.subplots_adjust(bottom=0.3)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    return fig


# WHAT: Figure F. Seconds of recording each scenario keeps, per recording.
# INPUT: The table from scenario_summary.
def plot_data_retention(scenarios):
    configs = sorted(scenarios["epoch_seconds"].unique())
    thresholds = sorted(scenarios["max_reconstructed_fraction"].unique())
    pairs = recording_order(zip(scenarios["subject_id"], scenarios["condition"]))
    width = 0.8 / len(thresholds)
    plot_style.apply()
    fig, axes = plt.subplots(1, len(configs), figsize=plot_style.SIZE["quality"], sharey=True, squeeze=False)
    for axis, seconds in zip(axes[0], configs):
        part = scenarios[scenarios["epoch_seconds"] == seconds]
        for index, threshold in enumerate(thresholds):
            heights = [
                part[(part["subject_id"] == s) & (part["condition"] == c)
                     & (part["max_reconstructed_fraction"] == threshold)]["retained_seconds"].sum()
                for s, c in pairs
            ]
            axis.bar(
                np.arange(len(pairs)) + (index - (len(thresholds) - 1) / 2) * width, heights, width,
                color=plot_style.SCENARIO_COLORS[index % len(plot_style.SCENARIO_COLORS)],
                label=scenario_label(threshold),
            )
        axis.set_xticks(np.arange(len(pairs)), _recording_labels(pairs), rotation=35)
        axis.set_title(f"{seconds:g}-second epochs")
        axis.set_ylabel("Retained recording (s)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Figure F. Data retention: CLEAN only vs exploratory scenarios")
    fig = plot_style.finish(fig)
    fig.subplots_adjust(bottom=0.3)
    fig.legend(
        handles, labels, title="Accepted max reconstructed share per channel",
        loc="lower center", ncol=len(labels), frameon=False,
    )
    return fig

# endregion
