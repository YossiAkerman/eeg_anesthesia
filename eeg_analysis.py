from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, sosfiltfilt, welch

# One sample is 2 ms. Conditions are always shown as Baseline, then IFT, then Cut.
SAMPLING_RATE_HZ = 500
CONDITION_ORDER = {"Baseline": 0, "IFT": 1, "Cut": 2}

# At 500 Hz one sample is 2 ms, so 50 samples is 100 ms and 250 samples is 500 ms.
# The primary analysis does not fill holes. These lengths are used only by the
# secondary reconstruction experiment. A local fill may use samples within
# 100 ms of a hole. A longer hole may try the other channels. A bridge longer
# than 500 ms is off unless an exploratory call asks for it.
GAP_SHORT_MAX = 50
GAP_MEDIUM_MAX = 250
# One second of recorded samples on each side, used to learn the other channels.
CROSS_CHANNEL_CONTEXT = 500
CROSS_CHANNEL_MIN_DONORS = 3
CROSS_CHANNEL_MAX_DONORS = 4
CROSS_CHANNEL_MIN_CORRELATION = 0.30
CROSS_CHANNEL_MIN_R2 = 0.25

# Ten-second analysis settings. Change them here to rerun the metrics.
# The old 5% imputed-sample rule is not used. Primary epochs must be fully observed.
EPOCH_SECONDS = 10
WELCH_NPERSEG = 1000
BANDPASS_LOW_HZ = 1.0
BANDPASS_HIGH_HZ = 60.0
# Band edges are exact. Area is split at each edge, so bands do not share area.
# Gamma stays 30–40 Hz. HighGamma is the 40–60 Hz range added to the analysis.
FREQUENCY_BANDS = (
    ("Delta", 1, 4),
    ("Theta", 4, 8),
    ("Alpha", 8, 13),
    ("Beta", 13, 30),
    ("Gamma", 30, 40),
    ("HighGamma", 40, 60),
)
FANO_Z_THRESHOLD = 2.0
FANO_BIN_SECONDS = 0.008


def _ordered_recordings(dataset):
    """Recordings sorted by subject, then Baseline, IFT, Cut."""
    return sorted(
        dataset["recordings"].items(),
        key=lambda item: (item[1]["subject_id"], CONDITION_ORDER[item[1]["condition"]]),
    )


def _true_runs(mask):
    """Inclusive start and end of each consecutive True stretch."""
    edges = np.diff(np.concatenate(([False], np.asarray(mask, dtype=bool), [False])).astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    return starts, ends


# Step 1. Load the CSV files and describe what is missing.


def recording_name(filename):
    """Read the subject and condition from a file name.

    014_baseline_filtered.csv is subject 014, Baseline.
    IFT stays IFT. A file named surgery is the Cut condition.
    """
    subject_id, stage, *_ = Path(filename).stem.split("_")
    condition = {"baseline": "Baseline", "ift": "IFT", "surgery": "Cut"}[stage.lower()]
    return subject_id, condition


def load_recordings(data_dir="data", sampling_rate_hz=SAMPLING_RATE_HZ):
    """Read every CSV in the data folder as it is stored.

    Missing samples stay NaN. Returns the sampling rate and one dictionary
    per recording, with the subject, condition, file name, and EEG table.
    """
    recordings = {}
    for path in sorted(Path(data_dir).glob("*.csv")):
        subject_id, condition = recording_name(path.name)
        recordings[f"{subject_id}_{condition}"] = {
            "subject_id": subject_id,
            "condition": condition,
            "source_file": path.name,
            "eeg": pd.read_csv(path),
        }
    return {"sampling_rate_hz": sampling_rate_hz, "recordings": recordings}


def recording_summary(dataset):
    """One row per recording: length, channels, and how much is missing.

    A channel with data has at least one sample. Completely missing channels
    are NaN from the first sample to the last, and they are included in the
    missing percentage.
    """
    rows = []
    for _, recording in _ordered_recordings(dataset):
        eeg = recording["eeg"]
        n_samples, n_channels = eeg.shape
        n_missing = int(eeg.isna().sum().sum())
        empty_channels = [column for column in eeg.columns if eeg[column].isna().all()]
        rows.append({
            "subject_id": recording["subject_id"],
            "condition": recording["condition"],
            "source_file": recording["source_file"],
            "n_samples": n_samples,
            "duration_seconds": n_samples / dataset["sampling_rate_hz"],
            "n_channels": n_channels,
            "n_channels_with_data": n_channels - len(empty_channels),
            "n_missing_values": n_missing,
            "missing_percent": 100.0 * n_missing / eeg.size,
            "completely_missing_channels": ", ".join(empty_channels),
        })
    return pd.DataFrame(rows)


def missing_percent_by_channel(dataset):
    """Missing percentage for every recording and channel. 100 means empty."""
    channel_names = sorted(
        {column for _, recording in _ordered_recordings(dataset) for column in recording["eeg"].columns},
        key=lambda name: int(name[2:]),
    )
    rows = {}
    for key, recording in _ordered_recordings(dataset):
        eeg = recording["eeg"]
        rows[key] = [100.0 * eeg[channel].isna().mean() for channel in channel_names]
    return pd.DataFrame.from_dict(rows, orient="index", columns=channel_names)


def plot_missing_percentages(dataset):
    """Heatmap of missing percentage by recording and channel."""
    table = missing_percent_by_channel(dataset)
    values = table.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(12, 4.8))
    image = ax.imshow(values, aspect="auto", vmin=0, vmax=100, cmap="YlOrRd")
    ax.set_xticks(np.arange(table.shape[1]))
    ax.set_xticklabels(table.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(table.shape[0]))
    ax.set_yticklabels(table.index)
    ax.set_xlabel("EEG channel")
    ax.set_ylabel("Recording")
    ax.set_title("Missing EEG values by recording and channel (%)")
    fig.colorbar(image, ax=ax).set_label("Missing values (%)")

    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            if value == 0:
                label = "0"
            else:
                label = f"{value:.1f}"
            ax.text(
                column_index,
                row_index,
                label,
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value >= 50 else "black",
            )

    fig.tight_layout()
    return fig


# Step 2. Label each missing stretch by its length.


def classify_missing_gaps(dataset):
    """Find each run of missing samples and label it by length.

    One sample is Single, 2–50 is Short, 51–250 is Medium, and a longer
    partial gap is Long. A channel missing from start to end is Complete
    and is counted separately, not as an ordinary gap. This function only
    describes missingness. The primary analysis does not fill these gaps.
    Returns a summary, one row per gap, and a stacked bar of ordinary gaps.
    """
    gap_rows = []
    summary_rows = []
    for _, recording in _ordered_recordings(dataset):
        eeg = recording["eeg"]
        n_samples = len(eeg)
        ordinary = {"Single": 0, "Short": 0, "Medium": 0, "Long": 0}
        n_complete = 0
        n_missing = 0
        longest_partial_ms = 0.0

        for channel in eeg.columns:
            missing = eeg[channel].isna().to_numpy()
            if not missing.any():
                continue
            for start, end in zip(*_true_runs(missing)):
                length = int(end - start + 1)
                duration_ms = length * 1000.0 / dataset["sampling_rate_hz"]
                if length == n_samples:
                    category = "Complete"
                    n_complete += 1
                elif length == 1:
                    category = "Single"
                elif length <= GAP_SHORT_MAX:
                    category = "Short"
                elif length <= GAP_MEDIUM_MAX:
                    category = "Medium"
                else:
                    category = "Long"

                n_missing += length
                if category != "Complete":
                    ordinary[category] += 1
                    longest_partial_ms = max(longest_partial_ms, duration_ms)

                gap_rows.append({
                    "subject_id": recording["subject_id"],
                    "condition": recording["condition"],
                    "channel": channel,
                    "start_sample": int(start),
                    "end_sample": int(end),
                    "gap_length_samples": length,
                    "gap_duration_ms": duration_ms,
                    "gap_category": category,
                })

        summary_rows.append({
            "subject_id": recording["subject_id"],
            "condition": recording["condition"],
            "n_gaps": sum(ordinary.values()),
            "n_single": ordinary["Single"],
            "n_short": ordinary["Short"],
            "n_medium": ordinary["Medium"],
            "n_long": ordinary["Long"],
            "n_complete_channels": n_complete,
            "n_missing_samples": n_missing,
            "missing_percent": 100.0 * n_missing / eeg.size,
            "longest_partial_gap_ms": longest_partial_ms,
        })

    gap_summary = pd.DataFrame(summary_rows)
    gap_details = pd.DataFrame(gap_rows)
    labels = [f"{row.subject_id} {row.condition}" for row in gap_summary.itertuples(index=False)]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bottom = np.zeros(len(gap_summary))
    for category, color in zip(("Single", "Short", "Medium", "Long"), colors):
        counts = gap_summary[f"n_{category.lower()}"].to_numpy()
        ax.bar(labels, counts, bottom=bottom, color=color, label=category, width=0.7)
        bottom = bottom + counts
    ax.set_xlabel("Recording")
    ax.set_ylabel("Number of gaps")
    ax.set_title("Missing EEG gaps by category")
    ax.legend(title="Gap category")
    fig.tight_layout()
    return gap_summary, gap_details, fig


# Step 3. Secondary reconstruction only. The primary analysis does not call this.


def _labels_from_gaps(gaps):
    """Subject and condition stored on the gap table, when that table was passed."""
    if gaps is None or len(gaps) == 0:
        return "", ""
    subject_id = gaps["subject_id"].iloc[0] if "subject_id" in gaps.columns else ""
    condition = gaps["condition"].iloc[0] if "condition" in gaps.columns else ""
    return subject_id, condition


def _line_between(values, start, end):
    """Straight line across [start, end] from the nearest recorded samples."""
    valid = np.flatnonzero(np.isfinite(values))
    left = valid[valid < start][-1]
    right = valid[valid > end][0]
    index = np.arange(start, end + 1)
    weight = (index - left) / (right - left)
    return (1 - weight) * values[left] + weight * values[right]


def _samples_within(values, first, last):
    """Finite sample indices in [first, last]. The window is an index distance."""
    if last < first or first >= len(values) or last < 0:
        return np.array([], dtype=int)
    first = max(0, int(first))
    last = min(len(values) - 1, int(last))
    index = np.arange(first, last + 1)
    return index[np.isfinite(values[index])]


def _span_line(values, left_index, right_index, start, end):
    """Line across [start, end] between two recorded sample indices."""
    index = np.arange(start, end + 1)
    weight = (index - left_index) / (right_index - left_index)
    return (1 - weight) * values[left_index] + weight * values[right_index]


def _local_fill(values, start, end):
    """Fill from samples whose indices are within 100 ms of the hole.

    The neighborhood is the 50 samples immediately before the hole and the
    50 samples immediately after it. It is not the next 50 finite samples
    wherever they happen to sit. One missing sample, or a side with only one
    finite sample inside that window, uses a straight line. Two or more
    finite samples on each side use PCHIP. Samples farther than 100 ms are
    not used. Returns the filled samples and the action name, or a reason
    when the hole cannot be filled.
    """
    left = _samples_within(values, start - GAP_SHORT_MAX, start - 1)
    right = _samples_within(values, end + 1, end + GAP_SHORT_MAX)
    if len(left) == 0 or len(right) == 0:
        return None, "skipped", "no recorded sample within 100 ms on both sides"
    if len(left) < 2 or len(right) < 2:
        return _span_line(values, left[-1], right[0], start, end), "linear", (
            "filled on the line between recorded samples within 100 ms of the hole"
        )
    index = np.concatenate([left, right])
    estimated = np.asarray(
        PchipInterpolator(index, values[index], extrapolate=False)(np.arange(start, end + 1)),
        dtype=float,
    )
    if not np.all(np.isfinite(estimated)):
        return None, "skipped", "local interpolation was not finite"
    return estimated, "pchip", (
        "filled with PCHIP from samples within 100 ms, one cycle at 10 Hz, of the hole"
    )


def _anchor_to_edges(estimated, values, start, end):
    """Shift a fill so it meets the recorded sample on each side.

    The other channels set the shape. A straight ramp removes the step that
    would otherwise appear where the hole starts and where it ends.
    """
    estimated = np.asarray(estimated, dtype=float).copy()
    left = values[start - 1] if start > 0 else np.nan
    right = values[end + 1] if end + 1 < len(values) else np.nan
    if not np.isfinite(left) and not np.isfinite(right):
        return estimated
    weight = np.linspace(0, 1, len(estimated)) if len(estimated) > 1 else np.array([0.5])
    if not np.isfinite(left):
        return estimated + (right - estimated[-1])
    if not np.isfinite(right):
        return estimated + (left - estimated[0])
    return estimated + (1 - weight) * (left - estimated[0]) + weight * (right - estimated[-1])


def _empty_cross_diagnostics():
    return {"n_donors": 0, "fit_r2": np.nan, "holdout_r2": np.nan}


def _r_squared(y, fitted):
    total = float(np.sum((y - y.mean()) ** 2))
    if total <= 0:
        return 0.0
    return 1.0 - float(np.sum((y - fitted) ** 2)) / total


def _cross_channel_fill(original, channel_index, start, end):
    """Estimate a hole from other channels, with a held-out side check.

    Donor weights are fit on one contiguous block beside the hole. The R²
    gate is computed on the other contiguous block, not on the fitting
    samples and not on the hole. Training R² is recorded and is not the
    acceptance test. The hole stays missing when either side lacks a
    contiguous recorded block, when fewer than three channels qualify, when
    the held-out R² is below the project setting, or when the estimate
    leaves the range already seen on the target.
    """
    n_samples, n_channels = original.shape
    gap = np.arange(start, end + 1)
    target = original[:, channel_index]
    left = np.arange(max(0, start - CROSS_CHANNEL_CONTEXT), start)
    right = np.arange(end + 1, min(n_samples, end + 1 + CROSS_CHANNEL_CONTEXT))
    diagnostics = _empty_cross_diagnostics()
    if (
        len(left) < 30
        or len(right) < 30
        or not np.all(np.isfinite(target[left]))
        or not np.all(np.isfinite(target[right]))
    ):
        return None, "skipped", (
            "held-out check needs a contiguous recorded block on each side of the hole"
        ), diagnostics

    if len(left) >= len(right):
        fit_idx, hold_idx = left, right
    else:
        fit_idx, hold_idx = right, left

    scores = []
    for donor in range(n_channels):
        if donor == channel_index or not np.all(np.isfinite(original[gap, donor])):
            continue
        if not np.all(np.isfinite(original[fit_idx, donor])):
            continue
        if not np.all(np.isfinite(original[hold_idx, donor])):
            continue
        target_part = target[fit_idx]
        donor_part = original[fit_idx, donor]
        if target_part.std() < 1e-8 or donor_part.std() < 1e-8:
            continue
        scores.append((abs(float(np.corrcoef(target_part, donor_part)[0, 1])), donor))
    scores.sort(reverse=True)
    donors = [donor for score, donor in scores if score >= CROSS_CHANNEL_MIN_CORRELATION]
    donors = donors[:CROSS_CHANNEL_MAX_DONORS]
    diagnostics["n_donors"] = len(donors)
    if len(donors) < CROSS_CHANNEL_MIN_DONORS:
        return None, "skipped", (
            "fewer than 3 other channels track this channel on the fitting side"
        ), diagnostics

    if len(fit_idx) < max(40, 10 * len(donors)):
        return None, "skipped", "not enough recorded samples on the fitting side", diagnostics

    y = target[fit_idx]
    scale_source = original[fit_idx][:, donors]
    center = scale_source.mean(axis=0)
    spread = scale_source.std(axis=0)
    spread[spread < 1e-8] = 1.0
    x_fit = np.column_stack([np.ones(len(fit_idx)), (scale_source - center) / spread])
    penalty = np.eye(x_fit.shape[1]) * len(fit_idx)
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(x_fit.T @ x_fit + penalty, x_fit.T @ y)
    diagnostics["fit_r2"] = _r_squared(y, x_fit @ weights)

    y_hold = target[hold_idx]
    x_hold = np.column_stack([
        np.ones(len(hold_idx)),
        (original[hold_idx][:, donors] - center) / spread,
    ])
    diagnostics["holdout_r2"] = _r_squared(y_hold, x_hold @ weights)
    if diagnostics["holdout_r2"] < CROSS_CHANNEL_MIN_R2:
        return None, "skipped", (
            "held-out side is not explained by the other channels "
            f"(holdout r2 {diagnostics['holdout_r2']:.2f}; fit r2 {diagnostics['fit_r2']:.2f} is not the test)"
        ), diagnostics

    x_gap = np.column_stack([
        np.ones(end - start + 1),
        (original[gap][:, donors] - center) / spread,
    ])
    estimated = _anchor_to_edges(x_gap @ weights, target, start, end)
    observed = target[np.isfinite(target)]
    low = float(observed.min())
    high = float(observed.max())
    pad = 0.25 * (high - low)
    if not np.all(np.isfinite(estimated)) or np.any(estimated < low - pad) or np.any(estimated > high + pad):
        return None, "skipped", (
            "the reconstruction left the range of this channel"
        ), diagnostics
    return estimated, "cross_channel", (
        f"filled from {len(donors)} other channels, holdout r2 {diagnostics['holdout_r2']:.2f}, "
        f"fit r2 {diagnostics['fit_r2']:.2f}"
    ), diagnostics


def _sample_status(action):
    """How the samples inside one logged hole should be read."""
    if action in {"linear", "pchip", "cross_channel"}:
        return "reconstructed"
    if action in {"bridge_pchip", "exploratory_bridge"}:
        return "bridged"
    return "left missing"


def impute_recording(eeg, gaps, bridge_long_gaps=False):
    """Fill gaps in one recording for the secondary experiment only.

    The original table is not changed, and this result is not an input to
    the primary analysis. Holes are read from the NaN runs. A hole of at
    most 50 samples is filled from samples within 100 ms of its edges.
    A longer hole tries the other channels. If that fails, a hole of at
    most 250 samples may be bridged from those nearby samples. A hole
    longer than 250 samples stays missing unless bridge_long_gaps is True,
    in which case the bridge is logged as exploratory_bridge. A channel
    with no recorded samples stays missing.
    Returns the filled copy, a row for every hole, and the fill counts.
    """
    original = eeg.to_numpy(dtype=float, copy=True)
    filled_values = original.copy()
    subject_id, condition = _labels_from_gaps(gaps)
    log_rows = []
    n_linear = 0
    n_pchip = 0
    n_bridge = 0
    n_bridge_gaps = 0
    n_cross = 0
    n_cross_gaps = 0
    n_exploratory = 0
    n_exploratory_gaps = 0
    n_skipped = 0

    for channel_index, channel in enumerate(eeg.columns):
        missing = np.isnan(original[:, channel_index])
        if not missing.any():
            continue
        channel_is_empty = not np.isfinite(original[:, channel_index]).any()
        for start, end in zip(*_true_runs(missing)):
            start = int(start)
            end = int(end)
            length = end - start + 1
            duration_ms = length * 1000.0 / SAMPLING_RATE_HZ
            diagnostics = _empty_cross_diagnostics()
            if channel_is_empty:
                category = "Complete"
                estimated, action, reason = None, "skipped", "channel has no recorded samples"
            elif length <= GAP_SHORT_MAX:
                category = "Single" if length == 1 else "Short"
                estimated, action, reason = _local_fill(original[:, channel_index], start, end)
            else:
                category = "Medium" if length <= GAP_MEDIUM_MAX else "Long"
                estimated, action, reason, diagnostics = _cross_channel_fill(
                    original, channel_index, start, end
                )
                if estimated is None and (length <= GAP_MEDIUM_MAX or bridge_long_gaps):
                    bridged, bridge_action, _ = _local_fill(original[:, channel_index], start, end)
                    if bridged is not None:
                        estimated = bridged
                        if length > GAP_MEDIUM_MAX:
                            action = "exploratory_bridge"
                            reason = (
                                "exploratory bridge longer than 500 ms; "
                                "excluded from the primary analysis"
                            )
                        else:
                            action = "bridge_pchip" if bridge_action == "pchip" else bridge_action
                            reason = (
                                "other channels were not accepted, so the hole was bridged "
                                "from samples within 100 ms of each edge"
                            )
                elif estimated is None and length > GAP_MEDIUM_MAX:
                    reason = f"{reason}; long-gap bridge is disabled"

            n_filled = 0
            if estimated is not None:
                filled_values[start:end + 1, channel_index] = estimated
                n_filled = length
                if action == "linear":
                    n_linear += n_filled
                elif action == "pchip":
                    n_pchip += n_filled
                elif action == "bridge_pchip":
                    n_bridge += n_filled
                    n_bridge_gaps += 1
                elif action == "cross_channel":
                    n_cross += n_filled
                    n_cross_gaps += 1
                elif action == "exploratory_bridge":
                    n_exploratory += n_filled
                    n_exploratory_gaps += 1
            else:
                n_skipped += 1

            log_rows.append({
                "subject_id": subject_id,
                "condition": condition,
                "channel": channel,
                "start_sample": start,
                "end_sample": end,
                "gap_length_samples": length,
                "gap_duration_ms": duration_ms,
                "gap_category": category,
                "action": action,
                "sample_status": _sample_status(action),
                "n_samples_filled": n_filled,
                "n_donors": diagnostics["n_donors"],
                "fit_r2": diagnostics["fit_r2"],
                "holdout_r2": diagnostics["holdout_r2"],
                "reason": reason,
            })

    filled = pd.DataFrame(filled_values, columns=eeg.columns, index=eeg.index)
    summary = {
        "subject_id": subject_id,
        "condition": condition,
        "n_missing_original": int(np.isnan(original).sum()),
        "n_linear_samples": n_linear,
        "n_pchip_samples": n_pchip,
        "n_bridge_samples": n_bridge,
        "n_bridge_gaps": n_bridge_gaps,
        "n_cross_channel_samples": n_cross,
        "n_cross_channel_gaps": n_cross_gaps,
        "n_exploratory_bridge_samples": n_exploratory,
        "n_exploratory_bridge_gaps": n_exploratory_gaps,
        "n_missing_remaining": int(filled.isna().sum().sum()),
        "n_skipped_gaps": n_skipped,
        "bridge_long_gaps": bool(bridge_long_gaps),
    }
    return filled, pd.DataFrame(log_rows), summary


def imputation_file_report(dataset, gap_logs):
    """One row per EEG file: holes filled, holes longer than 500 ms, and status.

    A hole is fixed when a value was written into it. A hole is too big when
    it is longer than 250 samples (500 ms) inside a channel that still has
    signal. With the default imputation settings those long holes stay
    missing. A channel that never recorded a sample stays empty.
    """
    rows = []
    for key, recording in _ordered_recordings(dataset):
        eeg = recording["eeg"]
        log = gap_logs.get(key, pd.DataFrame())
        filled_actions = {"linear", "pchip", "bridge_pchip", "cross_channel", "exploratory_bridge"}
        if len(log) == 0:
            n_holes = n_fixed = n_too_big = n_too_big_filled = n_left = 0
            channels_filled = []
            channels_empty = [
                channel for channel in eeg.columns if eeg[channel].isna().all()
            ]
        else:
            filled_mask = log["action"].isin(filled_actions)
            # A whole empty channel is not a dropout. Too big means longer than 500 ms.
            too_big_mask = (log["gap_category"] != "Complete") & (
                log["gap_length_samples"] > GAP_MEDIUM_MAX
            )
            fixed = log[filled_mask]
            too_big = log[too_big_mask]
            n_holes = int((log["gap_category"] != "Complete").sum())
            n_fixed = len(fixed)
            n_too_big = len(too_big)
            n_too_big_filled = int(too_big["action"].isin(filled_actions).sum())
            n_left = int(((log["action"] == "skipped") & (log["gap_category"] != "Complete")).sum())
            channels_filled = sorted(
                fixed["channel"].unique(), key=lambda name: int(name[2:])
            )
            channels_empty = sorted(
                log.loc[log["gap_category"] == "Complete", "channel"].unique(),
                key=lambda name: int(name[2:]),
            )
        if n_holes == 0 and channels_empty:
            status = "empty channels only"
        elif n_holes == 0:
            status = "no holes"
        elif n_left:
            status = "partial, some holes remain"
        elif channels_empty:
            status = "filled, empty channels remain"
        else:
            status = "filled"
        rows.append({
            "file": recording["source_file"],
            "recording": key,
            "status": status,
            "channels_with_signal": eeg.shape[1] - len(channels_empty),
            "channels_filled": ", ".join(channels_filled) if channels_filled else "None",
            "channels_left_empty": ", ".join(channels_empty) if channels_empty else "None",
            "n_holes": n_holes,
            "n_holes_fixed": n_fixed,
            "n_holes_too_big": n_too_big,
            "n_too_big_filled": n_too_big_filled,
            "n_holes_left": n_left,
        })
    return pd.DataFrame(rows)


def plot_imputation_example(original, imputed, gap_log):
    """Show one local short-gap fill and one fill taken from other channels.

    A smooth line only shows what the reconstruction did. It does not show
    that the missing EEG was recovered.
    """
    short_rows = gap_log[gap_log["action"] == "pchip"]
    longer_rows = gap_log[gap_log["action"] == "cross_channel"]
    if short_rows.empty or longer_rows.empty:
        raise ValueError("The gap log needs one local PCHIP gap and one cross-channel gap.")

    def _stands_alone(row):
        others = gap_log[
            (gap_log["channel"] == row["channel"])
            & (gap_log["start_sample"] != row["start_sample"])
        ]
        margin = 80
        start = int(row["start_sample"])
        end = int(row["end_sample"])
        nearby = others[
            (others["end_sample"] >= start - margin) & (others["start_sample"] <= end + margin)
        ]
        return nearby.empty

    alone = short_rows[short_rows.apply(_stands_alone, axis=1)]
    short_pool = alone if not alone.empty else short_rows
    shared_channels = sorted(
        set(short_pool["channel"]) & set(longer_rows["channel"]),
        key=lambda name: int(name[2:]),
    )
    if shared_channels:
        channel = shared_channels[0]
        short_gap = short_pool[short_pool["channel"] == channel].iloc[0]
        medium_gap = longer_rows[longer_rows["channel"] == channel].iloc[0]
    else:
        short_gap = short_pool.iloc[0]
        medium_gap = longer_rows.iloc[0]

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    for axis, gap, title in (
        (axes[0], short_gap, "Short gap, local PCHIP"),
        (axes[1], medium_gap, "Longer gap, other channels"),
    ):
        channel = gap["channel"]
        start = int(gap["start_sample"])
        end = int(gap["end_sample"])
        margin = max(80, end - start + 1)
        left = max(0, start - margin)
        right = min(len(original) - 1, end + margin)
        samples = np.arange(left, right + 1)
        original_window = original[channel].iloc[left:right + 1].to_numpy(dtype=float)
        imputed_window = imputed[channel].iloc[left:right + 1].to_numpy(dtype=float)
        axis.plot(samples, original_window, color="black", linewidth=1, label="Original")
        drew_fill = False
        for fill_start, fill_end in zip(*_true_runs(~np.isfinite(original_window))):
            axis.plot(
                samples[fill_start:fill_end + 1],
                imputed_window[fill_start:fill_end + 1],
                color="#E45756",
                linewidth=1.5,
                label="Reconstructed" if not drew_fill else None,
            )
            drew_fill = True
        axis.axvspan(start, end, color="#E45756", alpha=0.15, label="Filled samples")
        axis.set_title(f"{gap['subject_id']} {gap['condition']}, {channel}: {title}")
        axis.set_xlabel("Sample")
        axis.set_ylabel("EEG")
        axis.set_ylim(-500, 500)
        axis.legend(loc="upper right")

    fig.tight_layout()
    return fig



# Primary path. Observed samples only: filter each finite run, then keep fixed 10-second windows.


VALIDATION_GAP_LENGTHS = (1, 10, 25, 50, 100, 250, 500)
VALIDATION_SEED = 42
VALIDATION_MAX_CHANNELS = 2
VALIDATION_MAX_STARTS = 2
DOWNSTREAM_GAP_LENGTHS = (50, 250, 500)
BAND_NAMES = tuple(name for name, _, _ in FREQUENCY_BANDS)


def _channel_key(name):
    """Sort Ch1, Ch2, ... by the channel number."""
    return int(name[2:])


def bandpass_sos(sampling_rate_hz=SAMPLING_RATE_HZ):
    """Fourth-order Butterworth band-pass from 1 to 60 Hz."""
    return butter(
        4,
        [BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ],
        btype="bandpass",
        fs=sampling_rate_hz,
        output="sos",
    )


def _bandpass_pad_length(sos):
    """Pad length used by sosfiltfilt. A shorter run cannot be filtered."""
    n_sections = sos.shape[0]
    return 3 * (
        2 * n_sections + 1 - min(int(np.sum(sos[:, 2] == 0)), int(np.sum(sos[:, 5] == 0)))
    )


def bandpass_recording(eeg, sampling_rate_hz=SAMPLING_RATE_HZ):
    """Filter each continuous finite run from 1 to 60 Hz.

    The filter is a fourth-order Butterworth applied with sosfiltfilt.
    Forward-backward filtering pads the edges of each run, so samples near
    a run boundary are affected by that padding. A run is never joined to
    the samples across a NaN gap, and NaN is never replaced by zero.
    A run shorter than the padding is not filtered: those samples become
    NaN in the filtered table and False in the mask, so they cannot be
    treated later as filtered EEG. The input table is not modified.
    """
    sos = bandpass_sos(sampling_rate_hz)
    pad_length = _bandpass_pad_length(sos)
    filtered = pd.DataFrame(np.nan, index=eeg.index, columns=eeg.columns, dtype=float)
    mask = pd.DataFrame(False, index=eeg.index, columns=eeg.columns)
    n_filtered = 0
    n_too_short = 0
    for channel in eeg.columns:
        values = eeg[channel].to_numpy(dtype=float)
        output = np.full(values.shape, np.nan, dtype=float)
        kept = np.zeros(values.shape, dtype=bool)
        for start, end in zip(*_true_runs(np.isfinite(values))):
            if end - start + 1 <= pad_length:
                n_too_short += 1
                continue
            output[start:end + 1] = sosfiltfilt(sos, values[start:end + 1])
            kept[start:end + 1] = True
            n_filtered += 1
        filtered[channel] = output
        mask[channel] = kept
    info = {
        "low_hz": BANDPASS_LOW_HZ,
        "high_hz": BANDPASS_HIGH_HZ,
        "order": 4,
        "pad_samples": int(pad_length),
        "n_segments_filtered": n_filtered,
        "n_segments_too_short": n_too_short,
        "edge_effect": (
            f"sosfiltfilt pads each finite run. The first and last {pad_length} "
            "samples of a filtered run are influenced by that padding."
        ),
    }
    return filtered, mask, info


def _recording_status(channel_rows):
    """READY only when every channel that has signal accepts every window."""
    eligible = [row for row in channel_rows if row["eligible"]]
    if not eligible or not any(row["n_accepted"] for row in eligible):
        return "NOT READY"
    if all(row["status"] == "READY" for row in eligible):
        return "READY"
    return "PARTIAL"


def prepare_recording(
    original,
    filtered,
    subject_id,
    condition,
    sampling_rate_hz=SAMPLING_RATE_HZ,
    epoch_seconds=EPOCH_SECONDS,
):
    """Keep fixed 10-second windows of originally observed, filtered EEG.

    Windows are aligned to the start of the recording: 0–4999, 5000–9999,
    and so on. A leftover shorter than one window is an unused fragment,
    not a rejected epoch. A channel window is accepted only when all of its
    samples were finite in the original file and finite after filtering.
    A gap rejects that channel only. An empty channel is excluded.
    Samples are not imputed, and the old 5% imputed-sample rule is not used.
    """
    n_samples = len(original)
    epoch_length = int(epoch_seconds * sampling_rate_hz)
    n_windows = n_samples // epoch_length if epoch_length else 0
    n_unused = n_samples - n_windows * epoch_length
    rows = []
    epochs = []
    for channel in original.columns:
        original_values = original[channel].to_numpy(dtype=float)
        filtered_values = filtered[channel].to_numpy(dtype=float)
        observed = int(np.isfinite(original_values).sum())
        missing = n_samples - observed
        eligible = observed > 0
        n_accepted = 0
        n_missing_windows = 0
        n_unfiltered_windows = 0
        if eligible and epoch_length > 0:
            for window in range(n_windows):
                first = window * epoch_length
                last = first + epoch_length
                original_ok = bool(np.isfinite(original_values[first:last]).all())
                filtered_ok = bool(np.isfinite(filtered_values[first:last]).all())
                if original_ok and filtered_ok:
                    signal = filtered_values[first:last].copy()
                    epochs.append({
                        "subject_id": subject_id,
                        "condition": condition,
                        "channel": channel,
                        "start_sample": int(first),
                        "end_sample": int(last - 1),
                        "signal": signal,
                    })
                    n_accepted += 1
                elif not original_ok:
                    n_missing_windows += 1
                else:
                    n_unfiltered_windows += 1
        n_rejected = n_missing_windows + n_unfiltered_windows
        reasons = []
        if not eligible:
            reasons.append("channel has no recorded samples")
        if n_missing_windows:
            reasons.append(f"{n_missing_windows} windows rejected: missing sample")
        if n_unfiltered_windows:
            reasons.append(f"{n_unfiltered_windows} windows rejected: not filtered")
        if not eligible or n_accepted == 0:
            status = "NOT READY"
        elif n_rejected == 0 and n_windows > 0:
            status = "READY"
        else:
            status = "PARTIAL"
        rows.append({
            "subject_id": subject_id,
            "condition": condition,
            "channel": channel,
            "n_samples": n_samples,
            "duration_seconds": n_samples / sampling_rate_hz,
            "n_observed_samples": observed,
            "n_missing_samples": missing,
            "missing_percent": 100.0 * missing / n_samples if n_samples else np.nan,
            "n_windows": n_windows,
            "n_unused_fragment_samples": n_unused,
            "n_accepted": n_accepted,
            "n_rejected": n_rejected,
            "n_rejected_missing": n_missing_windows,
            "n_rejected_unfiltered": n_unfiltered_windows,
            "rejection_reason": "; ".join(reasons) if reasons else "None",
            "retained_seconds": n_accepted * epoch_seconds,
            "retained_percent": 100.0 * n_accepted * epoch_length / n_samples if n_samples else np.nan,
            "eligible": eligible,
            "status": status,
        })
    recording_status = _recording_status(rows)
    for row in rows:
        row["recording_status"] = recording_status
    return pd.DataFrame(rows), epochs


def subject_channel_sets(dataset):
    """Channels recorded at least once in every condition of a subject.

    The set does not depend on which condition has more accepted windows.
    A channel that is empty in any condition is left out of the set.
    """
    grouped = {}
    for _, recording in _ordered_recordings(dataset):
        grouped.setdefault(recording["subject_id"], []).append(recording)
    sets = {}
    for subject_id, recordings in grouped.items():
        present = []
        for recording in recordings:
            eeg = recording["eeg"]
            present.append({channel for channel in eeg.columns if eeg[channel].notna().any()})
        common = set.intersection(*present) if present else set()
        sets[subject_id] = sorted(common, key=_channel_key)
    return sets


def matched_channels(channel_epochs):
    """Channels with at least one accepted epoch in Baseline, IFT, and Cut."""
    seen = {}
    for epoch in channel_epochs:
        seen.setdefault(epoch["subject_id"], {}).setdefault(epoch["condition"], set()).add(epoch["channel"])
    matched = {}
    for subject_id, by_condition in seen.items():
        if not {"Baseline", "IFT", "Cut"} <= set(by_condition):
            matched[subject_id] = []
            continue
        common = set.intersection(*(by_condition[condition] for condition in ("Baseline", "IFT", "Cut")))
        matched[subject_id] = sorted(common, key=_channel_key)
    return matched


def synchronized_multichannel_epochs(dataset, channel_epochs, epoch_seconds=EPOCH_SECONDS):
    """Windows where every channel in the subject set is fully observed.

    The same channel set is used for Baseline, IFT, and Cut. A condition
    with no such window is NOT READY. No samples are created to fill it.
    """
    sets = subject_channel_sets(dataset)
    index = {
        (epoch["subject_id"], epoch["condition"], epoch["channel"], epoch["start_sample"]): epoch
        for epoch in channel_epochs
    }
    epochs = []
    coverage = []
    epoch_length = int(epoch_seconds * dataset["sampling_rate_hz"])
    for _, recording in _ordered_recordings(dataset):
        subject_id = recording["subject_id"]
        condition = recording["condition"]
        channels = sets.get(subject_id, [])
        set_id = ",".join(channels)
        n_windows = len(recording["eeg"]) // epoch_length if epoch_length else 0
        n_sync = 0
        if channels:
            for window in range(n_windows):
                start = window * epoch_length
                signals = []
                complete = True
                for channel in channels:
                    item = index.get((subject_id, condition, channel, start))
                    if item is None:
                        complete = False
                        break
                    signals.append(item["signal"])
                if not complete:
                    continue
                n_sync += 1
                epochs.append({
                    "subject_id": subject_id,
                    "condition": condition,
                    "start_sample": int(start),
                    "end_sample": int(start + epoch_length - 1),
                    "channels": list(channels),
                    "n_channels": len(channels),
                    "channel_set_id": set_id,
                    "data": pd.DataFrame(dict(zip(channels, signals))),
                })
        if not channels:
            status = "NOT READY"
            note = "no channel is recorded in every condition"
        elif n_sync == 0:
            status = "NOT READY"
            note = "no 10-second window is fully observed on every channel in the set"
        elif n_sync == n_windows:
            status = "READY"
            note = "None"
        else:
            status = "PARTIAL"
            note = "None"
        coverage.append({
            "subject_id": subject_id,
            "condition": condition,
            "channel_set_id": set_id if set_id else "None",
            "n_channels": len(channels),
            "n_windows": n_windows,
            "n_synchronized_epochs": n_sync,
            "status": status,
            "note": note,
        })
    return epochs, pd.DataFrame(coverage)


def _power_at(f0, p0, f1, p1, frequency):
    weight = (frequency - f0) / (f1 - f0)
    return p0 + weight * (p1 - p0)


def _band_powers_from_psd(frequencies, power):
    """Split the 1–60 Hz trapezoids at the band edges.

    The band areas do not overlap and do not leave a gap. Their sum is
    checked against one integral over the same 1–60 Hz interval.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    power = np.asarray(power, dtype=float)
    edges = [low for _, low, _ in FREQUENCY_BANDS] + [FREQUENCY_BANDS[-1][2]]
    areas = {name: 0.0 for name in BAND_NAMES}
    total = 0.0
    low_edge = edges[0]
    high_edge = edges[-1]
    for index in range(len(frequencies) - 1):
        f0 = float(frequencies[index])
        f1 = float(frequencies[index + 1])
        p0 = float(power[index])
        p1 = float(power[index + 1])
        if f1 <= f0 or f1 <= low_edge or f0 >= high_edge:
            continue
        left = max(f0, low_edge)
        right = min(f1, high_edge)
        total += (_power_at(f0, p0, f1, p1, left) + _power_at(f0, p0, f1, p1, right)) * (right - left) / 2.0
        points = [left]
        for edge in edges[1:-1]:
            if left < edge < right:
                points.append(float(edge))
        points.append(right)
        for start, stop in zip(points, points[1:]):
            if stop <= start:
                continue
            area = (
                _power_at(f0, p0, f1, p1, start) + _power_at(f0, p0, f1, p1, stop)
            ) * (stop - start) / 2.0
            mid = (start + stop) / 2.0
            for name, band_low, band_high in FREQUENCY_BANDS:
                last = name == BAND_NAMES[-1]
                if band_low <= mid < band_high or (last and band_low <= mid <= band_high):
                    areas[name] += area
                    break
    total = float(total)
    covered = float(sum(areas.values()))
    tolerance = 1e-6 * max(1.0, abs(total))
    if abs(covered - total) > tolerance:
        raise ValueError("Band powers do not cover the 1–60 Hz integral.")
    return areas, total


def welch_band_power(epochs, sampling_rate_hz=SAMPLING_RATE_HZ, nperseg=WELCH_NPERSEG):
    """Welch band power for each accepted channel-wise epoch.

    The segment is 1000 samples (2 seconds), so the bins are 0.5 Hz.
    Overlap is SciPy's default, half of that segment. Only finite epochs
    are measured. Absolute power is the band area. Relative power divides
    by the 1–60 Hz area. Rows keep the subject, condition, channel, and
    the original epoch start.
    """
    band_columns = [
        "subject_id", "condition", "channel", "start_sample", "band",
        "absolute_power", "relative_power", "total_power_1_60",
    ]
    spectrum_columns = [
        "subject_id", "condition", "channel", "start_sample", "frequency", "power",
    ]
    band_rows = []
    spectrum_rows = []
    for epoch in epochs:
        values = np.asarray(epoch["signal"], dtype=float)
        if len(values) < nperseg or not np.isfinite(values).all():
            continue
        frequencies, power = welch(values, fs=sampling_rate_hz, nperseg=nperseg)
        absolute, total = _band_powers_from_psd(frequencies, power)
        for frequency, value in zip(frequencies, power):
            if BANDPASS_LOW_HZ <= frequency <= BANDPASS_HIGH_HZ:
                spectrum_rows.append({
                    "subject_id": epoch["subject_id"],
                    "condition": epoch["condition"],
                    "channel": epoch["channel"],
                    "start_sample": epoch["start_sample"],
                    "frequency": float(frequency),
                    "power": float(value),
                })
        for name in BAND_NAMES:
            value = float(absolute[name])
            band_rows.append({
                "subject_id": epoch["subject_id"],
                "condition": epoch["condition"],
                "channel": epoch["channel"],
                "start_sample": epoch["start_sample"],
                "band": name,
                "absolute_power": value,
                "relative_power": value / total if total > 0 else np.nan,
                "total_power_1_60": total,
            })
    return pd.DataFrame(band_rows, columns=band_columns), pd.DataFrame(spectrum_rows, columns=spectrum_columns)


def spectral_exponent(spectra):
    """Fit the aperiodic exponent to the epoch-averaged spectrum.

    specparam is used in fixed aperiodic mode, with peak width 1–6 Hz,
    minimum peak height 0.05, and at most 6 peaks. The fit is repeated on
    1–60 Hz, which matches the filter, and on 1–40 Hz so the earlier range
    can still be read. It is also fit on 1–20 Hz, 20–40 Hz, and a 2–35 Hz
    sensitivity range. The 1 Hz and 60 Hz edges sit on the filter cutoff,
    so the narrower range is a check rather than a replacement. A failed
    fit stays in the table with a missing exponent. The exponent is not a
    measure of consciousness.
    """
    from specparam import SpectralModel

    fit_columns = [
        "subject_id", "condition", "channel", "frequency_range", "n_epochs",
        "exponent", "r_squared", "fit_note",
    ]
    curve_columns = [
        "subject_id", "condition", "channel", "frequency", "mean_power", "aperiodic_power",
    ]
    empty_fit = pd.DataFrame(columns=fit_columns)
    empty_curve = pd.DataFrame(columns=curve_columns)
    if spectra is None or spectra.empty:
        return empty_fit, empty_curve

    epoch_counts = (
        spectra.groupby(["subject_id", "condition", "channel"])["start_sample"].nunique()
    )
    averaged = (
        spectra.groupby(["subject_id", "condition", "channel", "frequency"], as_index=False)["power"]
        .mean()
        .rename(columns={"power": "mean_power"})
    )
    fit_rows = []
    curve_rows = []
    ranges = (
        ("1-60 Hz", 1, 60),
        ("1-40 Hz", 1, 40),
        ("2-35 Hz", 2, 35),
        ("1-20 Hz", 1, 20),
        ("20-40 Hz", 20, 40),
    )
    for (subject_id, condition, channel), channel_spectrum in averaged.groupby(
        ["subject_id", "condition", "channel"]
    ):
        frequencies = channel_spectrum["frequency"].to_numpy(dtype=float)
        power = channel_spectrum["mean_power"].to_numpy(dtype=float)
        n_epochs = int(epoch_counts.loc[(subject_id, condition, channel)])
        for label, low, high in ranges:
            selected = (frequencies >= low) & (frequencies <= high)
            exponent = np.nan
            r_squared = np.nan
            offset = np.nan
            note = "ok"
            if int(selected.sum()) < 4:
                note = "fewer than 4 frequency bins"
            elif not np.all(power[selected] > 0):
                note = "non-positive power"
            else:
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
                        r_squared = float(np.ravel(model.to_df()["gof_rsquared"])[0])
                    else:
                        note = "fit did not return a model"
                except Exception as error:
                    note = f"fit failed: {type(error).__name__}"
            fit_rows.append({
                "subject_id": subject_id,
                "condition": condition,
                "channel": channel,
                "frequency_range": label,
                "n_epochs": n_epochs,
                "exponent": exponent,
                "r_squared": r_squared,
                "fit_note": note,
            })
            if label == "1-60 Hz" and np.isfinite(exponent):
                fitted = 10 ** (offset - exponent * np.log10(frequencies[selected]))
                for frequency, observed, predicted in zip(frequencies[selected], power[selected], fitted):
                    curve_rows.append({
                        "subject_id": subject_id,
                        "condition": condition,
                        "channel": channel,
                        "frequency": float(frequency),
                        "mean_power": float(observed),
                        "aperiodic_power": float(predicted),
                    })
    return pd.DataFrame(fit_rows, columns=fit_columns), pd.DataFrame(curve_rows, columns=curve_columns)


def _lz_complexity(sequence):
    """Lempel-Ziv substring count used by antropy.lziv_complexity.

    The installed antropy package imports Numba, and that Numba build does
    not load with the NumPy version in this environment. This is the same
    integer algorithm antropy uses, including its published example:
    the sequence 1001111011000010 has complexity 6.
    """
    sequence = np.asarray(sequence, dtype=np.uint32)
    complexity = 1
    prefix_len = 1
    len_substring = 1
    max_len_substring = 1
    pointer = 0
    n_samples = len(sequence)
    while prefix_len + len_substring <= n_samples:
        if sequence[pointer + len_substring - 1] == sequence[prefix_len + len_substring - 1]:
            len_substring += 1
        else:
            max_len_substring = max(len_substring, max_len_substring)
            pointer += 1
            if pointer == prefix_len:
                complexity += 1
                prefix_len += max_len_substring
                pointer = 0
                max_len_substring = 1
            len_substring = 1
    if len_substring != 1:
        complexity += 1
    return complexity


def _normalized_lzc(binary):
    """antropy's normalized LZC: count / (n / log_b(n)), with b unique symbols."""
    sequence = np.asarray(binary, dtype=np.uint32)
    n_samples = len(sequence)
    base = int(np.sum(np.bincount(sequence) > 0))
    base = 2 if base < 2 else base
    return _lz_complexity(sequence) / (n_samples / (np.log(n_samples) / np.log(base)))


def lempel_ziv_complexity(epochs):
    """Normalized Lempel-Ziv complexity of each accepted channel epoch.

    Samples above that epoch's own mean become 1 and the rest become 0.
    The value is antropy's normalized complexity, count / (n / log2(n))
    for a binary sequence. It describes that binary sequence. It is not
    the Perturbational Complexity Index. An epoch that still contains a
    missing sample is skipped.
    """
    rows = []
    for epoch in epochs:
        values = np.asarray(epoch["signal"], dtype=float)
        if not np.isfinite(values).all():
            continue
        binary = (values > values.mean()).astype(int)
        rows.append({
            "subject_id": epoch["subject_id"],
            "condition": epoch["condition"],
            "channel": epoch["channel"],
            "start_sample": epoch["start_sample"],
            "lzc": float(_normalized_lzc(binary)),
        })
    return pd.DataFrame(rows, columns=["subject_id", "condition", "channel", "start_sample", "lzc"])


def fano_factor(
    epochs,
    coverage=None,
    sampling_rate_hz=SAMPLING_RATE_HZ,
    threshold=FANO_Z_THRESHOLD,
    bin_seconds=FANO_BIN_SECONDS,
):
    """Fano factor of event-onset counts on synchronized epochs.

    Each channel is z-scored inside its epoch. An onset is the first sample
    of an excursion whose absolute z-score is at least 2. Later samples in
    that excursion are not counted. Onsets are summed across the subject's
    channel set in 8 ms bins. The factor is the variance of those counts
    divided by their mean. The threshold and the bin width are researcher
    choices, not established physiological constants. These onsets are not
    neuronal spikes. A condition with no synchronized epoch is reported as
    NOT READY and is not given a number.
    """
    summary_columns = [
        "subject_id", "condition", "start_sample", "n_channels", "channel_set_id",
        "mean_event_count", "fano_factor", "status", "note",
    ]
    count_columns = [
        "subject_id", "condition", "start_sample", "channel_set_id", "time_seconds", "event_count",
    ]
    bin_size = max(1, int(round(bin_seconds * sampling_rate_hz)))
    summary_rows = []
    count_rows = []
    for epoch in epochs:
        data = epoch["data"]
        channels = []
        for channel in data.columns:
            values = data[channel].to_numpy(dtype=float)
            if np.isfinite(values).all():
                channels.append(values)
        if not channels:
            continue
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
            "n_channels": epoch.get("n_channels", len(channels)),
            "channel_set_id": epoch.get("channel_set_id", ",".join(data.columns)),
            "mean_event_count": mean_count,
            "fano_factor": factor,
            "status": "OK",
            "note": "None",
        })
        for index, count in enumerate(counts):
            count_rows.append({
                "subject_id": epoch["subject_id"],
                "condition": epoch["condition"],
                "start_sample": epoch["start_sample"],
                "channel_set_id": epoch.get("channel_set_id", ",".join(data.columns)),
                "time_seconds": index * bin_size / sampling_rate_hz,
                "event_count": int(count),
            })
    if coverage is not None and len(coverage):
        for row in coverage.itertuples(index=False):
            if row.status != "NOT READY":
                continue
            summary_rows.append({
                "subject_id": row.subject_id,
                "condition": row.condition,
                "start_sample": np.nan,
                "n_channels": row.n_channels,
                "channel_set_id": row.channel_set_id,
                "mean_event_count": np.nan,
                "fano_factor": np.nan,
                "status": "NOT READY",
                "note": row.note,
            })
    return (
        pd.DataFrame(summary_rows, columns=summary_columns),
        pd.DataFrame(count_rows, columns=count_columns),
    )


def dominant_band_table(band_power, channel_epochs):
    """Mean relative power and the largest band, on matched channels only."""
    matched = matched_channels(channel_epochs)
    columns = [
        "subject_id", "condition", "matched_channels", "n_matched_channels",
        "n_channel_epochs", *BAND_NAMES, "dominant_band", "note",
    ]
    rows = []
    subjects = sorted(matched) if matched else sorted(band_power["subject_id"].unique()) if len(band_power) else []
    for subject_id in subjects:
        channels = matched.get(subject_id, [])
        for condition in ("Baseline", "IFT", "Cut"):
            row = {
                "subject_id": subject_id,
                "condition": condition,
                "matched_channels": ", ".join(channels) if channels else "None",
                "n_matched_channels": len(channels),
                "n_channel_epochs": 0,
                "dominant_band": "not available",
                "note": "no matched-channel epochs",
            }
            for name in BAND_NAMES:
                row[name] = np.nan
            part = band_power[
                (band_power["subject_id"] == subject_id)
                & (band_power["condition"] == condition)
                & (band_power["channel"].isin(channels))
            ] if len(band_power) and channels else band_power.iloc[0:0]
            if len(part):
                means = part.groupby("band")["relative_power"].mean()
                for name in BAND_NAMES:
                    row[name] = float(means[name]) if name in means.index else np.nan
                finite = [name for name in BAND_NAMES if np.isfinite(row[name])]
                if finite:
                    row["dominant_band"] = max(finite, key=lambda name: row[name])
                    row["note"] = "matched channels only"
                row["n_channel_epochs"] = int(part.groupby(["channel", "start_sample"]).ngroups)
            rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def within_subject_comparison(band_power, exponents, lzc, fano, channel_epochs):
    """One descriptive row per subject and condition, on the matched channel set.

    Epochs are averaged. They are not treated as participants. Fano is the
    mean of synchronized epochs when that condition is usable.
    """
    bands = dominant_band_table(band_power, channel_epochs)
    rows = []
    for band_row in bands.itertuples(index=False):
        subject_id = band_row.subject_id
        condition = band_row.condition
        channels = [] if band_row.matched_channels == "None" else band_row.matched_channels.split(", ")
        exponent_1_60 = np.nan
        exponent_1_40 = np.nan
        exponent_2_35 = np.nan
        if len(exponents) and channels:
            part = exponents[
                (exponents["subject_id"] == subject_id)
                & (exponents["condition"] == condition)
                & (exponents["channel"].isin(channels))
            ]
            full = part[part["frequency_range"] == "1-60 Hz"]["exponent"]
            wide = part[part["frequency_range"] == "1-40 Hz"]["exponent"]
            narrow = part[part["frequency_range"] == "2-35 Hz"]["exponent"]
            if full.notna().any():
                exponent_1_60 = float(full.mean())
            if wide.notna().any():
                exponent_1_40 = float(wide.mean())
            if narrow.notna().any():
                exponent_2_35 = float(narrow.mean())
        mean_lzc = np.nan
        if len(lzc) and channels:
            part = lzc[
                (lzc["subject_id"] == subject_id)
                & (lzc["condition"] == condition)
                & (lzc["channel"].isin(channels))
            ]
            if len(part):
                mean_lzc = float(part["lzc"].mean())
        mean_fano = np.nan
        fano_status = "NOT READY"
        fano_channels = "None"
        if len(fano):
            part = fano[(fano["subject_id"] == subject_id) & (fano["condition"] == condition)]
            usable = part[part["status"] == "OK"] if "status" in part.columns else part
            if len(usable) and usable["fano_factor"].notna().any():
                mean_fano = float(usable["fano_factor"].mean())
                fano_status = "OK"
                fano_channels = str(usable["channel_set_id"].iloc[0])
            elif len(part):
                fano_status = str(part["status"].iloc[0]) if "status" in part.columns else "NOT READY"
                fano_channels = str(part["channel_set_id"].iloc[0]) if "channel_set_id" in part.columns else "None"
        rows.append({
            "subject_id": subject_id,
            "condition": condition,
            "matched_channels": band_row.matched_channels,
            "n_matched_channels": band_row.n_matched_channels,
            "n_channel_epochs": band_row.n_channel_epochs,
            "dominant_band": band_row.dominant_band,
            "mean_relative_delta": band_row.Delta,
            "mean_relative_theta": band_row.Theta,
            "mean_relative_alpha": band_row.Alpha,
            "mean_relative_beta": band_row.Beta,
            "mean_relative_gamma": band_row.Gamma,
            "mean_relative_high_gamma": band_row.HighGamma,
            "mean_exponent_1_60": exponent_1_60,
            "mean_exponent_1_40": exponent_1_40,
            "mean_exponent_2_35": exponent_2_35,
            "mean_lzc": mean_lzc,
            "mean_fano": mean_fano,
            "fano_status": fano_status,
            "fano_channel_set": fano_channels,
        })
    return pd.DataFrame(rows)


def method_decisions():
    """Decisions that apply to this analysis, and the limit of each one."""
    rows = [
        ("Observed samples only", "Primary metrics use original finite samples.", "Gaps are not recovered, so retained time can be short."),
        ("Fixed 10-second grid", "Windows stay aligned to the recording start.", "A valid stretch that crosses a boundary is split and may be rejected."),
        ("Channel-wise acceptance", "One channel's gap does not reject another channel.", "Channels in the same condition can rest on different windows."),
        ("Matched channels", "Cross-condition means use channels accepted in all three conditions.", "A channel missing from one condition drops out of the comparison."),
        ("Synchronized Fano set", "The set is every channel that is not empty in any condition.", "One empty channel, or gaps that do not overlap, makes Fano NOT READY."),
        ("Band-pass 1–60 Hz", "Each finite run is filtered from 1 to 60 Hz, so 40–60 Hz stays in the signal.", "Forward-backward filtering affects samples near each run edge. Power from 40 to 60 Hz can include muscle activity."),
        ("Welch 2-second segments", "1000 samples give 0.5 Hz bins. HighGamma is the added 40–60 Hz band.", "A 10-second epoch gives only a few Welch segments."),
        ("Spectral exponent", "specparam fixed mode on 1–60 Hz, with 1–40 Hz and 2–35 Hz kept for comparison.", "The exponent is not consciousness, and the 1 Hz and 60 Hz edges can bend it."),
        ("Normalized LZC", "Mean threshold and antropy's normalized complexity, computed with the same algorithm.", "This is binary-sequence complexity, not PCI. The antropy package cannot be imported here because Numba does not support the installed NumPy."),
        ("Fano factor", "Onset counts at |z| >= 2 in 8 ms bins.", "The threshold and bin are researcher choices. The onsets are not spikes."),
        ("Secondary reconstruction", "Artificial gaps are scored on held-out samples. Long bridges are off by default.", "Thresholds for donors, correlation, and R² are settings under test, not validated constants."),
        ("Two subjects", "Results are shown separately for 014 and 015.", "These are descriptive findings, not population estimates."),
    ]
    return pd.DataFrame(rows, columns=["decision", "what_was_done", "limitation"])


def plot_observed_filter(original, filtered, channel, start_sample, end_sample):
    """Original and filtered EEG around one gap. The gap stays empty."""
    samples = np.arange(start_sample, end_sample + 1)
    fig, axis = plt.subplots(figsize=(10, 3.6))
    axis.plot(samples, original[channel].iloc[start_sample:end_sample + 1], color="black", linewidth=1, label="Original")
    axis.plot(samples, filtered[channel].iloc[start_sample:end_sample + 1], color="#4C78A8", linewidth=1, label="Filtered 1–60 Hz")
    axis.set_xlabel("Sample")
    axis.set_ylabel("EEG")
    axis.set_title(f"{channel}: filtering stops at the gap")
    axis.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_epoch_counts(readiness):
    """Accepted and rejected channel-windows for each recording."""
    eligible = readiness[readiness["eligible"]]
    grouped = (
        eligible.groupby(["subject_id", "condition"], sort=False)[["n_accepted", "n_rejected"]]
        .sum()
        .reset_index()
    )
    labels = [f"{row.subject_id} {row.condition}" for row in grouped.itertuples(index=False)]
    fig, axis = plt.subplots(figsize=(9, 4.4))
    position = np.arange(len(grouped))
    axis.bar(position - 0.18, grouped["n_accepted"], width=0.36, color="#54A24B", label="Accepted")
    axis.bar(position + 0.18, grouped["n_rejected"], width=0.36, color="#E45756", label="Rejected")
    axis.set_xticks(position)
    axis.set_xticklabels(labels, rotation=30, ha="right")
    axis.set_ylabel("Channel-windows")
    axis.set_title("Accepted and rejected 10-second channel windows")
    axis.legend()
    fig.tight_layout()
    return fig


def plot_retained_percent(readiness):
    """Retained percentage of each recording and channel."""
    subjects = list(dict.fromkeys(readiness["subject_id"]))
    fig, axes = plt.subplots(len(subjects), 1, figsize=(12, 3.2 * len(subjects)), squeeze=False)
    for axis, subject_id in zip(axes[:, 0], subjects):
        part = readiness[readiness["subject_id"] == subject_id]
        values = part.pivot(index="condition", columns="channel", values="retained_percent")
        values = values.reindex(index=[c for c in ("Baseline", "IFT", "Cut") if c in values.index])
        values = values.reindex(columns=sorted(values.columns, key=_channel_key))
        image = axis.imshow(values.to_numpy(dtype=float), aspect="auto", vmin=0, vmax=100, cmap="YlGn")
        axis.set_xticks(np.arange(values.shape[1]))
        axis.set_xticklabels(values.columns, rotation=45, ha="right")
        axis.set_yticks(np.arange(values.shape[0]))
        axis.set_yticklabels(values.index)
        axis.set_title(f"Subject {subject_id}: retained observed EEG (%)")
        fig.colorbar(image, ax=axis).set_label("Retained (%)")
    fig.tight_layout()
    return fig


def plot_mean_psd(spectra, channel_epochs):
    """Mean Welch spectrum for each subject and condition, on matched channels."""
    fig, axis = plt.subplots(figsize=(9, 4.6))
    if spectra is None or spectra.empty:
        axis.text(0.5, 0.5, "No accepted epochs", ha="center", va="center")
        axis.set_axis_off()
        return fig
    matched = matched_channels(channel_epochs)
    colors = {"Baseline": "#4C78A8", "IFT": "#F58518", "Cut": "#E45756"}
    drew = False
    for subject_id, channels in matched.items():
        if not channels:
            continue
        part = spectra[(spectra["subject_id"] == subject_id) & (spectra["channel"].isin(channels))]
        for condition in ("Baseline", "IFT", "Cut"):
            condition_part = part[part["condition"] == condition]
            if condition_part.empty:
                continue
            mean_power = condition_part.groupby("frequency")["power"].mean()
            axis.plot(
                mean_power.index,
                mean_power.to_numpy(),
                color=colors[condition],
                linestyle="-" if subject_id == sorted(matched)[0] else "--",
                label=f"{subject_id} {condition}",
            )
            drew = True
    if not drew:
        axis.text(0.5, 0.5, "No channel is accepted in every condition", ha="center", va="center")
        axis.set_axis_off()
        return fig
    axis.set_xlim(BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ)
    axis.set_xlabel("Frequency (Hz)")
    axis.set_ylabel("Mean power")
    axis.set_title("Welch PSD on channels accepted in every condition")
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    return fig


def plot_lzc(lzc):
    """Mean normalized LZC by recording and channel."""
    fig, axis = plt.subplots(figsize=(12, 4.8))
    if lzc is None or lzc.empty:
        axis.text(0.5, 0.5, "No accepted epochs", ha="center", va="center")
        axis.set_axis_off()
        return fig
    summary = lzc.groupby(["subject_id", "condition", "channel"], as_index=False)["lzc"].mean()
    summary["recording"] = summary["subject_id"] + " " + summary["condition"]
    values = summary.pivot(index="recording", columns="channel", values="lzc")
    order = []
    for subject_id in list(dict.fromkeys(summary["subject_id"])):
        for condition in ("Baseline", "IFT", "Cut"):
            label = f"{subject_id} {condition}"
            if label in values.index:
                order.append(label)
    values = values.reindex(order)
    values = values.reindex(columns=sorted(values.columns, key=_channel_key))
    image = axis.imshow(values.to_numpy(dtype=float), aspect="auto", cmap="viridis")
    axis.set_xticks(np.arange(values.shape[1]))
    axis.set_xticklabels(values.columns, rotation=45, ha="right")
    axis.set_yticks(np.arange(values.shape[0]))
    axis.set_yticklabels(values.index)
    axis.set_title("Mean normalized Lempel-Ziv complexity")
    fig.colorbar(image, ax=axis).set_label("Normalized LZC")
    fig.tight_layout()
    return fig


def _score_reconstruction(truth, estimate):
    """Error on the masked samples only."""
    if estimate is None or not np.all(np.isfinite(estimate)) or len(estimate) != len(truth):
        return {"success": False, "rmse": np.nan, "nrmse": np.nan, "mae": np.nan, "correlation": np.nan}
    error = np.asarray(estimate, dtype=float) - np.asarray(truth, dtype=float)
    rmse = float(np.sqrt(np.mean(error ** 2)))
    scale = float(np.std(truth))
    correlation = np.nan
    if scale > 1e-8 and float(np.std(estimate)) > 1e-8:
        correlation = float(np.corrcoef(truth, estimate)[0, 1])
    return {
        "success": True,
        "rmse": rmse,
        "nrmse": rmse / scale if scale > 1e-8 else np.nan,
        "mae": float(np.mean(np.abs(error))),
        "correlation": correlation,
    }


def _candidate_starts(values, gap_length, context):
    """Starts of a gap whose context on both sides is a finite contiguous block."""
    need = context + gap_length + context
    if len(values) < need:
        return np.array([], dtype=int)
    finite = np.isfinite(values).astype(np.int32)
    window = np.convolve(finite, np.ones(need, dtype=np.int32), mode="valid")
    return np.flatnonzero(window == need) + context


def _reconstruction_attempts(original, channel_index, start, end):
    """Try each secondary method on a copy. The gap itself is not used to fit."""
    masked = np.array(original, dtype=float, copy=True)
    masked[start:end + 1, channel_index] = np.nan
    length = end - start + 1
    attempts = []
    if length <= GAP_SHORT_MAX:
        estimate, action, reason = _local_fill(masked[:, channel_index], start, end)
        attempts.append({
            "method": action if estimate is not None else "local",
            "estimate": estimate,
            "reason": reason,
            "fit_r2": np.nan,
            "holdout_r2": np.nan,
        })
    else:
        estimate, _, reason, diagnostics = _cross_channel_fill(masked, channel_index, start, end)
        attempts.append({
            "method": "cross_channel",
            "estimate": estimate,
            "reason": reason,
            "fit_r2": diagnostics["fit_r2"],
            "holdout_r2": diagnostics["holdout_r2"],
        })
        bridged, bridge_action, bridge_reason = _local_fill(masked[:, channel_index], start, end)
        if length > GAP_MEDIUM_MAX:
            method = "exploratory_bridge"
        elif bridged is not None and bridge_action == "linear":
            method = "bridge_linear"
        else:
            method = "bridge_pchip"
        attempts.append({
            "method": method,
            "estimate": bridged,
            "reason": bridge_reason if bridged is not None else "bridge was not available",
            "fit_r2": np.nan,
            "holdout_r2": np.nan,
        })
    return attempts


def _first_complete_epoch(eeg, epoch_length):
    """First grid window that is finite on at least one channel."""
    n_windows = len(eeg) // epoch_length
    for channel in eeg.columns:
        values = eeg[channel].to_numpy(dtype=float)
        for window in range(n_windows):
            start = window * epoch_length
            if np.isfinite(values[start:start + epoch_length]).all():
                return channel, start
    return None, None


def _metric_snapshot(signal, subject_id, condition, channel, start_sample):
    """Band power, LZC, and single-channel Fano for one finite epoch."""
    frame = pd.DataFrame({channel: np.asarray(signal, dtype=float)})
    filtered, _, _ = bandpass_recording(frame)
    filtered_signal = filtered[channel].to_numpy(dtype=float)
    epoch = {
        "subject_id": subject_id,
        "condition": condition,
        "channel": channel,
        "start_sample": start_sample,
        "end_sample": start_sample + len(filtered_signal) - 1,
        "signal": filtered_signal,
    }
    bands, _ = welch_band_power([epoch])
    lzc = lempel_ziv_complexity([epoch])
    fano_epoch = {
        "subject_id": subject_id,
        "condition": condition,
        "start_sample": start_sample,
        "n_channels": 1,
        "channel_set_id": channel,
        "data": filtered,
    }
    fano, _ = fano_factor([fano_epoch])
    return bands, lzc, fano


def validate_reconstruction(
    dataset,
    gap_lengths=VALIDATION_GAP_LENGTHS,
    seed=VALIDATION_SEED,
    max_channels=VALIDATION_MAX_CHANNELS,
    max_starts=VALIDATION_MAX_STARTS,
):
    """Mask known samples and score the reconstruction on those samples only.

    Placements are drawn with a fixed seed from originally complete stretches.
    Cross-channel weights are fit on one side of the artificial gap and the
    acceptance R² is taken from the other side. RMSE, MAE, and correlation
    use the masked samples, not the samples used to fit the model.
    A second table compares band power, LZC, and single-channel Fano on one
    originally complete 10-second epoch when such an epoch exists.
    """
    rng = np.random.default_rng(seed)
    score_rows = []
    experiment_id = 0
    for _, recording in _ordered_recordings(dataset):
        eeg = recording["eeg"]
        values = eeg.to_numpy(dtype=float, copy=True)
        for gap_length in gap_lengths:
            available = []
            for channel_index, channel in enumerate(eeg.columns):
                starts = _candidate_starts(values[:, channel_index], gap_length, CROSS_CHANNEL_CONTEXT)
                if len(starts):
                    available.append((channel_index, channel, starts))
            if not available:
                continue
            take = min(max_channels, len(available))
            chosen = [available[index] for index in rng.choice(len(available), size=take, replace=False)]
            chosen.sort(key=lambda item: item[0])
            for channel_index, channel, starts in chosen:
                take_starts = min(max_starts, len(starts))
                selected = sorted(int(value) for value in rng.choice(starts, size=take_starts, replace=False))
                for start in selected:
                    end = start + gap_length - 1
                    experiment_id += 1
                    truth = values[start:end + 1, channel_index].copy()
                    for attempt in _reconstruction_attempts(values, channel_index, start, end):
                        scored = _score_reconstruction(truth, attempt["estimate"])
                        score_rows.append({
                            "experiment_id": experiment_id,
                            "subject_id": recording["subject_id"],
                            "condition": recording["condition"],
                            "channel": channel,
                            "gap_start": int(start),
                            "gap_length_samples": int(gap_length),
                            "gap_duration_ms": gap_length * 1000.0 / dataset["sampling_rate_hz"],
                            "method": attempt["method"],
                            "success": scored["success"],
                            "failure_reason": "None" if scored["success"] else attempt["reason"],
                            "n_test_samples": int(gap_length),
                            "rmse": scored["rmse"],
                            "nrmse": scored["nrmse"],
                            "mae": scored["mae"],
                            "correlation": scored["correlation"],
                            "fit_r2": attempt["fit_r2"],
                            "holdout_r2": attempt["holdout_r2"],
                        })

    downstream_rows = []
    epoch_length = int(EPOCH_SECONDS * dataset["sampling_rate_hz"])
    for _, recording in _ordered_recordings(dataset):
        eeg = recording["eeg"]
        channel, epoch_start = _first_complete_epoch(eeg, epoch_length)
        if channel is None:
            downstream_rows.append({
                "subject_id": recording["subject_id"],
                "condition": recording["condition"],
                "channel": "None",
                "start_sample": np.nan,
                "gap_length_samples": np.nan,
                "method": "None",
                "success": False,
                "relative_power_mae": np.nan,
                "lzc_original": np.nan,
                "lzc_reconstructed": np.nan,
                "lzc_difference": np.nan,
                "fano_original": np.nan,
                "fano_reconstructed": np.nan,
                "fano_difference": np.nan,
                "note": "no originally complete 10-second epoch",
            })
            continue
        channel_index = list(eeg.columns).index(channel)
        original_values = eeg.to_numpy(dtype=float, copy=True)
        original_epoch = original_values[epoch_start:epoch_start + epoch_length, channel_index].copy()
        original_bands, original_lzc, original_fano = _metric_snapshot(
            original_epoch, recording["subject_id"], recording["condition"], channel, epoch_start
        )
        for gap_length in DOWNSTREAM_GAP_LENGTHS:
            gap_start = epoch_start + (epoch_length - gap_length) // 2
            gap_end = gap_start + gap_length - 1
            if gap_start - CROSS_CHANNEL_CONTEXT < 0 or gap_end + CROSS_CHANNEL_CONTEXT >= len(eeg):
                continue
            for attempt in _reconstruction_attempts(original_values, channel_index, gap_start, gap_end):
                row = {
                    "subject_id": recording["subject_id"],
                    "condition": recording["condition"],
                    "channel": channel,
                    "start_sample": int(epoch_start),
                    "gap_length_samples": int(gap_length),
                    "method": attempt["method"],
                    "success": attempt["estimate"] is not None,
                    "relative_power_mae": np.nan,
                    "lzc_original": float(original_lzc["lzc"].iloc[0]) if len(original_lzc) else np.nan,
                    "lzc_reconstructed": np.nan,
                    "lzc_difference": np.nan,
                    "fano_original": float(original_fano["fano_factor"].iloc[0]) if len(original_fano) else np.nan,
                    "fano_reconstructed": np.nan,
                    "fano_difference": np.nan,
                    "note": "single-channel comparison on one complete epoch",
                }
                if attempt["estimate"] is None:
                    row["note"] = attempt["reason"]
                    downstream_rows.append(row)
                    continue
                reconstructed = original_epoch.copy()
                reconstructed[gap_start - epoch_start:gap_end - epoch_start + 1] = attempt["estimate"]
                bands, lzc_table, fano_table = _metric_snapshot(
                    reconstructed, recording["subject_id"], recording["condition"], channel, epoch_start
                )
                if len(original_bands) and len(bands):
                    merged = original_bands[["band", "relative_power"]].merge(
                        bands[["band", "relative_power"]], on="band", suffixes=("_original", "_reconstructed")
                    )
                    row["relative_power_mae"] = float(
                        np.mean(np.abs(merged["relative_power_original"] - merged["relative_power_reconstructed"]))
                    )
                if len(lzc_table):
                    row["lzc_reconstructed"] = float(lzc_table["lzc"].iloc[0])
                    row["lzc_difference"] = row["lzc_reconstructed"] - row["lzc_original"]
                if len(fano_table) and np.isfinite(fano_table["fano_factor"].iloc[0]):
                    row["fano_reconstructed"] = float(fano_table["fano_factor"].iloc[0])
                    if np.isfinite(row["fano_original"]):
                        row["fano_difference"] = row["fano_reconstructed"] - row["fano_original"]
                downstream_rows.append(row)
    scores = pd.DataFrame(score_rows)
    downstream = pd.DataFrame(downstream_rows)
    return scores, downstream


def conclusions_from_results(readiness, comparison, coverage, validation):
    """Sentences built from the calculated tables. No stored result is reused."""
    lines = []
    if readiness is None or readiness.empty:
        return ["No observed-only epochs were prepared."]
    accepted = int(readiness.loc[readiness["eligible"], "n_accepted"].sum())
    rejected = int(readiness.loc[readiness["eligible"], "n_rejected"].sum())
    lines.append(
        f"The observed-only path accepted {accepted} channel-windows and rejected {rejected}. "
        "A rejected window has at least one original missing sample or was not filtered."
    )
    for row in (
        readiness[readiness["eligible"]]
        .groupby(["subject_id", "condition"], sort=False)[["n_accepted", "retained_seconds"]]
        .sum()
        .reset_index()
        .itertuples(index=False)
    ):
        lines.append(
            f"{row.subject_id} {row.condition}: {int(row.n_accepted)} accepted channel-windows, "
            f"{row.retained_seconds:.0f} channel-seconds retained."
        )
    if comparison is not None and len(comparison):
        for row in comparison.itertuples(index=False):
            lines.append(
                f"{row.subject_id} {row.condition}: dominant band {row.dominant_band} "
                f"on {row.n_matched_channels} matched channels; "
                f"mean LZC {row.mean_lzc if np.isfinite(row.mean_lzc) else 'not available'}; "
                f"Fano status {row.fano_status}."
            )
    if coverage is not None and len(coverage):
        not_ready = coverage[coverage["status"] == "NOT READY"]
        if len(not_ready):
            labels = ", ".join(f"{row.subject_id} {row.condition}" for row in not_ready.itertuples(index=False))
            lines.append(f"Synchronized multichannel epochs are NOT READY for {labels}.")
        else:
            lines.append("Every condition has at least one synchronized multichannel epoch.")
    if validation is not None and len(validation):
        n_experiments = int(validation["experiment_id"].nunique()) if "experiment_id" in validation.columns else len(validation)
        success = validation[validation["success"]] if "success" in validation.columns else validation
        lines.append(
            f"The secondary validation ran {n_experiments} artificial-gap experiments "
            f"and {len(success)} method attempts produced a finite reconstruction. "
            "Those reconstructions are not used in the primary results. "
            "The donor, correlation, and R² settings were not treated as validated constants."
        )
    lines.append(
        "There are two subjects. The comparisons describe these recordings. "
        "They do not estimate a population effect."
    )
    return lines
