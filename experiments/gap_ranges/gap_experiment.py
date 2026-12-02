"""Isolated experiment: how artificial gap length affects EEG reconstruction.

This module does not modify the research pipeline. It reads the original
recordings, masks known samples in memory, and scores Linear interpolation
against local PCHIP. Hidden samples are used only after reconstruction,
when the error is calculated.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eeg_analysis
import plot_style

# region EXPERIMENT SETTINGS
# These cutoffs are design choices for this study. They are not published
# EEG standards, and they do not change impute_recording.
SAMPLING_RATE_HZ = eeg_analysis.SAMPLING_RATE_HZ
RANDOM_SEED = 42
GAP_LENGTHS_SAMPLES = (1, 5, 10, 25, 50, 125, 250, 500)
EXPLORATORY_GAP_MIN_SAMPLES = 50
PCHIP_CONTEXT_SAMPLES = 50
MAX_TRIALS = 30
EPOCH_SECONDS = (5, 10)
EPOCH_LENGTH_SAMPLES = {
    5: 5 * SAMPLING_RATE_HZ,
    10: 10 * SAMPLING_RATE_HZ,
}
MIN_PLACEMENT_EPOCH_SECONDS = 5
WELCH_NPERSEG = 1000
WELCH_NOVERLAP = 500
FREQUENCY_BANDS = eeg_analysis.FREQUENCY_BANDS
METHODS = ("linear", "pchip")
METHOD_LABELS = {"linear": "Linear", "pchip": "Local PCHIP"}
# Population standard deviation of the clean epoch. A one-sample gap has no
# standard deviation of its own, so the epoch is the normalizer.
EPOCH_STD_DDOF = 0

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DATA_DIR = ROOT / "data"
# endregion


def gap_duration_ms(n_samples, sampling_rate_hz=SAMPLING_RATE_HZ):
    """Convert a gap length in samples to milliseconds."""
    return float(n_samples) * 1000.0 / float(sampling_rate_hz)


def epoch_length_samples(epoch_seconds):
    """Return the sample count for a 5-second or 10-second epoch."""
    if epoch_seconds not in EPOCH_LENGTH_SAMPLES:
        raise ValueError(f"Unsupported epoch length: {epoch_seconds}")
    return EPOCH_LENGTH_SAMPLES[epoch_seconds]


def channel_values(series):
    """Copy one channel as floats. Non-numeric cells become missing values."""
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def finite_runs(values):
    """Return [start, end) intervals of consecutive finite samples."""
    finite = np.isfinite(values)
    padded = np.concatenate(([False], finite, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def missing_runs(values):
    """Return [start, end) intervals of consecutive missing samples."""
    missing = ~np.isfinite(values)
    padded = np.concatenate(([False], missing, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def mask_gap(values, start, end):
    """Return a copy with [start, end) replaced by NaN. The input is unchanged."""
    masked = np.array(values, dtype=float, copy=True)
    masked[start:end] = np.nan
    return masked


def local_support_indices(masked, start, end, context=PCHIP_CONTEXT_SAMPLES):
    """Finite sample positions within `context` samples on each side of a gap.

    The gap itself is excluded. Samples farther than `context` positions
    from the gap are excluded, so the fit cannot see the rest of the recording.
    """
    left_lo = max(0, start - context)
    right_hi = min(len(masked), end + context)
    left = np.flatnonzero(np.isfinite(masked[left_lo:start])) + left_lo
    right = np.flatnonzero(np.isfinite(masked[end:right_hi])) + end
    if len(left) == 0 or len(right) == 0:
        return np.array([], dtype=int)
    return np.concatenate((left, right))


def reconstruct_linear(masked, start, end):
    """Fill [start, end) from the nearest finite sample on each side.

    The function reads `masked` only. Hidden original samples are not an input.
    Returns None when either side has no finite sample.
    """
    if start < 0 or end > len(masked) or start >= end:
        return None
    left_positions = np.flatnonzero(np.isfinite(masked[:start]))
    right_positions = np.flatnonzero(np.isfinite(masked[end:]))
    if len(left_positions) == 0 or len(right_positions) == 0:
        return None
    left = int(left_positions[-1])
    right = int(end + right_positions[0])
    query = np.arange(start, end)
    weight = (query - left) / (right - left)
    estimated = (1.0 - weight) * masked[left] + weight * masked[right]
    if not np.all(np.isfinite(estimated)):
        return None
    return estimated


def reconstruct_pchip(masked, start, end, context=PCHIP_CONTEXT_SAMPLES):
    """Fill [start, end) with PCHIP fit on the local observed context only.

    Requires at least one finite sample within `context` positions on each
    side. Extrapolation is disabled. Returns None instead of using another
    method when the context or the interpolant is not usable.
    """
    if start < 0 or end > len(masked) or start >= end:
        return None
    indices = local_support_indices(masked, start, end, context=context)
    if len(indices) < 2:
        return None
    if indices[0] >= start or indices[-1] < end:
        return None
    spline = PchipInterpolator(indices, masked[indices], extrapolate=False)
    estimated = np.asarray(spline(np.arange(start, end)), dtype=float)
    if not np.all(np.isfinite(estimated)):
        return None
    return estimated


def root_mean_squared_error(original, reconstructed):
    difference = np.asarray(original, dtype=float) - np.asarray(reconstructed, dtype=float)
    return float(np.sqrt(np.mean(np.square(difference))))


def mean_absolute_error(original, reconstructed):
    difference = np.asarray(original, dtype=float) - np.asarray(reconstructed, dtype=float)
    return float(np.mean(np.abs(difference)))


def pearson_correlation(original, reconstructed):
    """Correlation of the hidden gap and its reconstruction.

    One sample, or either sequence with zero variance, has no defined
    Pearson correlation. Those cases return NaN.
    """
    original = np.asarray(original, dtype=float)
    reconstructed = np.asarray(reconstructed, dtype=float)
    if original.size < 2:
        return np.nan
    if np.std(original) == 0 or np.std(reconstructed) == 0:
        return np.nan
    return float(np.corrcoef(original, reconstructed)[0, 1])


def normalized_rmse(rmse, epoch_values):
    """Divide RMSE by the standard deviation of a clean analysis epoch."""
    if not np.isfinite(rmse):
        return np.nan
    scale = float(np.std(np.asarray(epoch_values, dtype=float), ddof=EPOCH_STD_DDOF))
    if scale == 0 or not np.isfinite(scale):
        return np.nan
    return float(rmse / scale)


def place_epoch(run_start, run_end, gap_start, gap_end, epoch_len):
    """Place a finite epoch that contains the gap, centered when the run allows."""
    if epoch_len < 1 or run_end - run_start < epoch_len or gap_end - gap_start > epoch_len:
        return None
    gap_mid = (gap_start + gap_end - 1) / 2.0
    ideal = int(np.round(gap_mid - (epoch_len - 1) / 2.0))
    earliest = max(run_start, gap_end - epoch_len)
    latest = min(gap_start, run_end - epoch_len)
    if earliest > latest:
        return None
    return int(min(max(ideal, earliest), latest))


def _valid_starts_for_run(run_start, run_end, gap_length, context, min_epoch_samples):
    if run_end - run_start < min_epoch_samples:
        return None
    first = run_start + context
    last = run_end - gap_length - context
    if first > last:
        return None
    return first, last


def select_placements(eeg, gap_length, rng, max_trials=MAX_TRIALS, context=PCHIP_CONTEXT_SAMPLES):
    """Choose up to `max_trials` non-overlapping gaps for one recording and length.

    Channels in file order share the trial budget one placement at a time.
    A later pass fills any budget the shorter channels could not use.
    Gaps on one channel do not overlap. The same time may be used on another channel.
    """
    min_epoch = epoch_length_samples(MIN_PLACEMENT_EPOCH_SECONDS)
    pools = {}
    for channel in eeg.columns:
        values = channel_values(eeg[channel])
        runs = finite_runs(values)
        chunks = []
        for run_start, run_end in runs:
            bounds = _valid_starts_for_run(run_start, run_end, gap_length, context, min_epoch)
            if bounds is None:
                continue
            first, last = bounds
            starts = np.arange(first, last + 1)
            run_ids = np.empty(starts.size, dtype=np.int32)
            run_ids[:] = len(chunks)
            chunks.append((starts, run_ids, run_start, run_end))
        if not chunks:
            continue
        starts = np.concatenate([item[0] for item in chunks])
        run_ids = np.concatenate([item[1] for item in chunks])
        order = rng.permutation(starts.size)
        pools[channel] = {
            "starts": starts[order],
            "run_ids": run_ids[order],
            "runs": [(item[2], item[3]) for item in chunks],
            "cursor": 0,
        }

    channels = list(pools)
    chosen = {channel: [] for channel in channels}
    selected = []
    remaining = max_trials

    def take(channel):
        pool = pools[channel]
        starts = pool["starts"]
        cursor = pool["cursor"]
        while cursor < starts.size:
            start = int(starts[cursor])
            cursor += 1
            overlaps = any(
                start < previous + gap_length and previous < start + gap_length
                for previous in chosen[channel]
            )
            if overlaps:
                continue
            pool["cursor"] = cursor
            run_start, run_end = pool["runs"][int(pool["run_ids"][cursor - 1])]
            return start, run_start, run_end
        pool["cursor"] = cursor
        return None

    while remaining:
        progressed = False
        for channel in channels:
            picked = take(channel)
            if picked is None:
                continue
            start, run_start, run_end = picked
            chosen[channel].append(start)
            selected.append({
                "channel": channel,
                "gap_start": start,
                "run_start": run_start,
                "run_end": run_end,
            })
            remaining -= 1
            progressed = True
            if remaining == 0:
                break
        if not progressed:
            break
    return selected


def band_powers(values, sampling_rate_hz=SAMPLING_RATE_HZ):
    """Absolute band power with the same edges as welch_band_power.

    A shared boundary belongs to the higher band. Gamma keeps 40 Hz.
    No extra filter is applied here.
    """
    frequencies, power = welch(
        np.asarray(values, dtype=float),
        fs=sampling_rate_hz,
        nperseg=WELCH_NPERSEG,
        noverlap=WELCH_NOVERLAP,
    )
    absolute = {}
    for name, low, high in FREQUENCY_BANDS:
        if name == "Gamma":
            selected = (frequencies >= low) & (frequencies <= high)
        else:
            selected = (frequencies >= low) & (frequencies < high)
        if not np.any(selected):
            absolute[name] = np.nan
        else:
            absolute[name] = float(np.trapezoid(power[selected], frequencies[selected]))
    return absolute


def _relative_powers(absolute):
    total = float(np.nansum(list(absolute.values())))
    if not np.isfinite(total) or total <= 0:
        return {name: np.nan for name in absolute}, np.nan
    return {name: value / total for name, value in absolute.items()}, total


def _epoch_std(values, epoch_start, epoch_len):
    if epoch_start is None:
        return np.nan
    segment = values[epoch_start:epoch_start + epoch_len]
    if segment.size != epoch_len or not np.isfinite(segment).all():
        return np.nan
    return float(np.std(segment, ddof=EPOCH_STD_DDOF))


def _spectral_rows(identity, values, estimate, epoch_seconds, epoch_start):
    epoch_len = epoch_length_samples(epoch_seconds)
    original_epoch = values[epoch_start:epoch_start + epoch_len]
    reconstructed = original_epoch.copy()
    local_start = identity["gap_start_sample"] - epoch_start
    local_end = identity["gap_end_sample"] + 1 - epoch_start
    reconstructed[local_start:local_end] = estimate
    original_absolute = band_powers(original_epoch)
    reconstructed_absolute = band_powers(reconstructed)
    original_relative, original_total = _relative_powers(original_absolute)
    reconstructed_relative, reconstructed_total = _relative_powers(reconstructed_absolute)
    relative_errors = [
        abs(reconstructed_relative[name] - original_relative[name])
        for name, _, _ in FREQUENCY_BANDS
    ]
    mean_abs_relative = float(np.nanmean(relative_errors))
    rows = []
    for name, _, _ in FREQUENCY_BANDS:
        rows.append({
            **identity,
            "epoch_seconds": epoch_seconds,
            "epoch_length_samples": epoch_len,
            "epoch_start_sample": int(epoch_start),
            "band": name,
            "absolute_power_original": original_absolute[name],
            "absolute_power_reconstructed": reconstructed_absolute[name],
            "absolute_power_difference": reconstructed_absolute[name] - original_absolute[name],
            "relative_power_original": original_relative[name],
            "relative_power_reconstructed": reconstructed_relative[name],
            "relative_power_difference": reconstructed_relative[name] - original_relative[name],
            "mean_abs_relative_power_error": mean_abs_relative,
            "total_power_original": original_total,
            "total_power_reconstructed": reconstructed_total,
            "total_power_difference": reconstructed_total - original_total,
        })
    return rows


def evaluate_placement(values, placement, subject_id, condition, gap_length, context=PCHIP_CONTEXT_SAMPLES):
    """Score Linear and local PCHIP on one artificial gap.

    Both methods see the same masked copy. The original gap is kept aside
    and compared only after each reconstruction returns.
    """
    gap_start = int(placement["gap_start"])
    gap_end = gap_start + int(gap_length)
    run_start = int(placement["run_start"])
    run_end = int(placement["run_end"])
    hidden = np.array(values[gap_start:gap_end], dtype=float, copy=True)
    exploratory = gap_length > EXPLORATORY_GAP_MIN_SAMPLES
    trial_id = f"{subject_id}|{condition}|{placement['channel']}|{gap_length}|{gap_start}"
    identity = {
        "trial_id": trial_id,
        "subject_id": subject_id,
        "condition": condition,
        "channel": placement["channel"],
        "gap_start_sample": gap_start,
        "gap_end_sample": gap_end - 1,
        "gap_length_samples": int(gap_length),
        "gap_length_ms": gap_duration_ms(gap_length),
        "exploratory_only": bool(exploratory),
    }

    epochs = {}
    epoch_failure = None
    for seconds in EPOCH_SECONDS:
        epoch_len = epoch_length_samples(seconds)
        epoch_start = place_epoch(run_start, run_end, gap_start, gap_end, epoch_len)
        if seconds == MIN_PLACEMENT_EPOCH_SECONDS and epoch_start is None:
            epoch_failure = "5-second epoch could not be placed inside the finite run"
            break
        if epoch_start is None:
            epochs[seconds] = None
            continue
        segment = values[epoch_start:epoch_start + epoch_len]
        if segment.size != epoch_len or not np.isfinite(segment).all():
            epoch_failure = "analysis epoch was not finite before masking"
            break
        epochs[seconds] = epoch_start
    if epoch_failure is not None:
        rows = []
        for method in METHODS:
            rows.append({
                **identity,
                "method": method,
                "success": False,
                "failure_reason": epoch_failure,
                "rmse": np.nan,
                "mae": np.nan,
                "pearson_r": np.nan,
                "nrmse_5s": np.nan,
                "nrmse_10s": np.nan,
                "epoch_std_5s": np.nan,
                "epoch_std_10s": np.nan,
                "epoch_start_5s": np.nan,
                "epoch_start_10s": np.nan,
            })
        return rows, []

    masked = mask_gap(values, gap_start, gap_end)
    # The held-out samples must not remain visible to either method.
    if np.isfinite(masked[gap_start:gap_end]).any():
        raise RuntimeError("Artificial gap was not hidden before reconstruction.")

    std_5 = _epoch_std(values, epochs[5], epoch_length_samples(5))
    std_10 = _epoch_std(values, epochs[10], epoch_length_samples(10)) if epochs[10] is not None else np.nan
    trial_rows = []
    spectral_rows = []
    for method in METHODS:
        if method == "linear":
            estimate = reconstruct_linear(masked, gap_start, gap_end)
            failure = "no finite sample on both sides" if estimate is None else ""
        else:
            estimate = reconstruct_pchip(masked, gap_start, gap_end, context=context)
            failure = "local PCHIP context was insufficient or not finite" if estimate is None else ""
        # Reconstruction must not write into the masked observations.
        if np.isfinite(masked[gap_start:gap_end]).any():
            raise RuntimeError("Reconstruction wrote into the masked gap.")
        if estimate is None:
            trial_rows.append({
                **identity,
                "method": method,
                "success": False,
                "failure_reason": failure,
                "rmse": np.nan,
                "mae": np.nan,
                "pearson_r": np.nan,
                "nrmse_5s": np.nan,
                "nrmse_10s": np.nan,
                "epoch_std_5s": std_5,
                "epoch_std_10s": std_10,
                "epoch_start_5s": epochs[5],
                "epoch_start_10s": epochs[10] if epochs[10] is not None else np.nan,
            })
            continue
        rmse = root_mean_squared_error(hidden, estimate)
        trial_rows.append({
            **identity,
            "method": method,
            "success": True,
            "failure_reason": "",
            "rmse": rmse,
            "mae": mean_absolute_error(hidden, estimate),
            "pearson_r": pearson_correlation(hidden, estimate),
            "nrmse_5s": normalized_rmse(rmse, values[epochs[5]:epochs[5] + epoch_length_samples(5)]),
            "nrmse_10s": (
                normalized_rmse(rmse, values[epochs[10]:epochs[10] + epoch_length_samples(10)])
                if epochs[10] is not None else np.nan
            ),
            "epoch_std_5s": std_5,
            "epoch_std_10s": std_10,
            "epoch_start_5s": epochs[5],
            "epoch_start_10s": epochs[10] if epochs[10] is not None else np.nan,
        })
        for seconds, epoch_start in epochs.items():
            if epoch_start is None:
                continue
            spectral_rows.extend(
                _spectral_rows({**identity, "method": method}, values, estimate, seconds, epoch_start)
            )
    return trial_rows, spectral_rows


def _gap_has_local_context(values, start, end, context=PCHIP_CONTEXT_SAMPLES):
    left = values[max(0, start - context):start]
    right = values[end:end + context]
    if left.size == 0 or right.size == 0:
        return False
    return bool(np.isfinite(left).any() and np.isfinite(right).any())


def epoch_quality_table(dataset, context=PCHIP_CONTEXT_SAMPLES):
    """Count clean and structurally reconstructable windows on each channel.

    Windows start at sample 0 and do not overlap. A short remainder is discarded
    and its length is stored on every row for that channel and epoch length.
    Reconstructable means every gap that touches the window has a finite sample
    within the local context on both sides. It does not mean the window is
    accepted for the research analysis.
    """
    rows = []
    for _, recording in _ordered_recordings(dataset):
        eeg = recording["eeg"]
        for channel in eeg.columns:
            values = channel_values(eeg[channel])
            gaps = missing_runs(values)
            gap_context = [
                _gap_has_local_context(values, start, end, context=context)
                for start, end in gaps
            ]
            gap_lengths = [end - start for start, end in gaps]
            for seconds in EPOCH_SECONDS:
                epoch_len = epoch_length_samples(seconds)
                n_windows = len(values) // epoch_len
                tail = int(len(values) % epoch_len)
                for index in range(n_windows):
                    epoch_start = index * epoch_len
                    epoch_end = epoch_start + epoch_len
                    overlapping = [
                        gap_index
                        for gap_index, (start, end) in enumerate(gaps)
                        if start < epoch_end and end > epoch_start
                    ]
                    n_missing = int(np.sum(~np.isfinite(values[epoch_start:epoch_end])))
                    longest = max((gap_lengths[gap_index] for gap_index in overlapping), default=0)
                    rows.append({
                        "subject_id": recording["subject_id"],
                        "condition": recording["condition"],
                        "channel": channel,
                        "epoch_seconds": seconds,
                        "epoch_length_samples": epoch_len,
                        "epoch_start_sample": epoch_start,
                        "n_missing_samples": n_missing,
                        "missing_fraction": n_missing / epoch_len,
                        "n_gaps": len(overlapping),
                        "longest_gap_samples": int(longest),
                        "longest_gap_ms": gap_duration_ms(longest),
                        "total_missing_ms": gap_duration_ms(n_missing),
                        "is_clean": n_missing == 0,
                        "structurally_reconstructable": bool(
                            n_missing > 0 and overlapping and all(gap_context[gap_index] for gap_index in overlapping)
                        ),
                        "longest_gap_exceeds_50": bool(longest > EXPLORATORY_GAP_MIN_SAMPLES),
                        "discarded_tail_samples": tail,
                    })
    return pd.DataFrame(rows)


def _ordered_recordings(dataset):
    return sorted(
        dataset["recordings"].items(),
        key=lambda item: (
            item[1]["subject_id"],
            eeg_analysis.CONDITION_ORDER.get(item[1]["condition"], len(eeg_analysis.CONDITION_ORDER)),
            item[0],
        ),
    )


def _finite_stat(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "mean": np.nan,
            "median": np.nan,
            "q25": np.nan,
            "q75": np.nan,
            "iqr": np.nan,
        }
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    return {
        "mean": float(np.mean(values)),
        "median": float(median),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def summarize_trials(trials):
    """Error statistics by subject, condition, gap length, and method.

    Failed reconstructions stay in the counts. Means and percentiles use
    successful finite scores only, so one failure does not erase the errors
    of the reconstructions that returned a number.
    """
    rows = []
    if trials.empty:
        return pd.DataFrame(rows)
    group_columns = ["subject_id", "condition", "gap_length_samples", "gap_length_ms", "method", "exploratory_only"]
    for keys, group in trials.groupby(group_columns, dropna=False, sort=False):
        subject_id, condition, gap_samples, gap_ms, method, exploratory = keys
        successes = group[group["success"]]
        row = {
            "subject_id": subject_id,
            "condition": condition,
            "gap_length_samples": int(gap_samples),
            "gap_length_ms": float(gap_ms),
            "method": method,
            "exploratory_only": bool(exploratory),
            "n_trials": int(len(group)),
            "n_success": int(group["success"].sum()),
            "n_failure": int((~group["success"]).sum()),
            "success_rate": float(group["success"].mean()),
        }
        for column in ("rmse", "mae", "pearson_r", "nrmse_5s", "nrmse_10s"):
            stats = _finite_stat(successes[column])
            for name, value in stats.items():
                row[f"{column}_{name}"] = value
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["_condition_order"] = summary["condition"].map(eeg_analysis.CONDITION_ORDER)
    summary["_method_order"] = summary["method"].map({name: index for index, name in enumerate(METHODS)})
    summary = summary.sort_values(
        ["subject_id", "_condition_order", "gap_length_samples", "_method_order"]
    ).drop(columns=["_condition_order", "_method_order"])
    return summary.reset_index(drop=True)


def _recording_labels(frame):
    ordered = frame[["subject_id", "condition"]].drop_duplicates()
    ordered["_condition_order"] = ordered["condition"].map(eeg_analysis.CONDITION_ORDER)
    ordered = ordered.sort_values(["subject_id", "_condition_order"])
    labels = [f"{row.subject_id} {row.condition}" for row in ordered.itertuples(index=False)]
    keys = list(zip(ordered["subject_id"], ordered["condition"]))
    return keys, labels


def _recording_color(label_index):
    palette = [
        plot_style.CONDITION_COLORS["Baseline"],
        plot_style.CONDITION_COLORS["Cut"],
        plot_style.CONDITION_COLORS["IFT"],
        "#6B3A6B",
        "#3E6B2C",
        "#8C5A2B",
    ]
    return palette[label_index % len(palette)]


def plot_reconstruction_example(dataset, trials, path):
    """Plot one held-out gap with the original signal and both reconstructions."""
    usable = trials[trials["success"]].copy()
    counts = usable.groupby("trial_id")["method"].nunique()
    both = counts[counts == len(METHODS)].index
    usable = usable[usable["trial_id"].isin(both) & (usable["method"] == "linear")]
    fig, ax = plt.subplots(figsize=(10.4, 4.2))
    plot_style.apply()
    if usable.empty:
        ax.set_title("No gap was reconstructed by both methods")
        plot_style.style_axis(ax, grid=None)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return fig
    preferred = usable[usable["gap_length_samples"] == PCHIP_CONTEXT_SAMPLES]
    pool = preferred if not preferred.empty else usable
    pool = pool.sort_values("rmse")
    example = pool.iloc[len(pool) // 2]
    recording = dataset["recordings"][f"{example['subject_id']}_{example['condition']}"]
    values = channel_values(recording["eeg"][example["channel"]])
    gap_start = int(example["gap_start_sample"])
    gap_end = int(example["gap_end_sample"]) + 1
    masked = mask_gap(values, gap_start, gap_end)
    linear = reconstruct_linear(masked, gap_start, gap_end)
    pchip = reconstruct_pchip(masked, gap_start, gap_end)
    view = max(PCHIP_CONTEXT_SAMPLES, gap_end - gap_start, 80)
    left = max(0, gap_start - view)
    right = min(len(values), gap_end + view)
    samples = np.arange(left, right)
    ax.plot(samples, values[left:right], color=plot_style.INK, linewidth=1.15, label="Original")
    gap_samples = np.arange(gap_start, gap_end)
    ax.plot(gap_samples, linear, color=plot_style.IMPUTED, linewidth=1.4, label="Linear")
    ax.plot(gap_samples, pchip, color=plot_style.CONDITION_COLORS["Baseline"], linewidth=1.4, label="Local PCHIP")
    ax.axvspan(gap_start, gap_end, color=plot_style.IMPUTED, alpha=0.14, label="Masked interval")
    duration = gap_duration_ms(gap_end - gap_start)
    ax.set_title(
        f"{example['subject_id']} {example['condition']}, {example['channel']}: "
        f"{gap_end - gap_start} samples ({duration:.0f} ms)"
    )
    ax.set_xlabel("Sample")
    ax.set_ylabel("EEG")
    ax.legend(loc="upper right")
    plot_style.style_axis(ax, grid=None)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_error_by_gap_length(summary, path):
    """Median RMSE and its interquartile range against gap duration."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), sharey=True)
    plot_style.apply()
    for ax, method in zip(axes, METHODS):
        part = summary[summary["method"] == method]
        keys, labels = _recording_labels(part) if not part.empty else ([], [])
        for index, (subject_id, condition) in enumerate(keys):
            recording = part[(part["subject_id"] == subject_id) & (part["condition"] == condition)]
            recording = recording.sort_values("gap_length_ms")
            ax.plot(
                recording["gap_length_ms"],
                recording["rmse_median"],
                color=_recording_color(index),
                marker="o",
                linewidth=1.2,
                label=labels[index],
            )
            ax.fill_between(
                recording["gap_length_ms"],
                recording["rmse_q25"],
                recording["rmse_q75"],
                color=_recording_color(index),
                alpha=0.12,
            )
        ax.set_xscale("log")
        ax.set_title(METHOD_LABELS[method])
        ax.set_xlabel("Gap duration (ms)")
        plot_style.style_axis(ax)
    axes[0].set_ylabel("RMSE (median and IQR)")
    axes[1].legend(loc="upper left", fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def _spectral_trial_summary(spectral):
    if spectral.empty:
        return spectral
    trial = spectral.drop_duplicates(["trial_id", "method", "epoch_seconds", "gap_length_samples"])
    rows = []
    group_columns = ["subject_id", "condition", "method", "epoch_seconds", "gap_length_samples", "gap_length_ms"]
    for keys, group in trial.groupby(group_columns, sort=False):
        stats = _finite_stat(group["mean_abs_relative_power_error"])
        subject_id, condition, method, epoch_seconds, gap_samples, gap_ms = keys
        rows.append({
            "subject_id": subject_id,
            "condition": condition,
            "method": method,
            "epoch_seconds": int(epoch_seconds),
            "gap_length_samples": int(gap_samples),
            "gap_length_ms": float(gap_ms),
            "error_mean": stats["mean"],
            "error_median": stats["median"],
            "error_q25": stats["q25"],
            "error_q75": stats["q75"],
        })
    return pd.DataFrame(rows)


def plot_spectral_preservation(spectral, path):
    """Mean absolute relative band-power error against gap duration."""
    summary = _spectral_trial_summary(spectral)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), sharey=True)
    plot_style.apply()
    for ax, seconds in zip(axes, EPOCH_SECONDS):
        part = summary[summary["epoch_seconds"] == seconds] if not summary.empty else summary
        if part.empty:
            ax.set_title(f"{seconds}-second epochs")
            plot_style.style_axis(ax)
            continue
        keys, labels = _recording_labels(part)
        for index, (subject_id, condition) in enumerate(keys):
            for method, linestyle in (("linear", "-"), ("pchip", "--")):
                recording = part[
                    (part["subject_id"] == subject_id)
                    & (part["condition"] == condition)
                    & (part["method"] == method)
                ].sort_values("gap_length_ms")
                if recording.empty:
                    continue
                ax.plot(
                    recording["gap_length_ms"],
                    recording["error_mean"],
                    color=_recording_color(index),
                    linestyle=linestyle,
                    marker="o",
                    markersize=3.5,
                    linewidth=1.15,
                    label=f"{labels[index]}, {METHOD_LABELS[method]}",
                )
        ax.set_xscale("log")
        ax.set_title(f"{seconds}-second epochs")
        ax.set_xlabel("Gap duration (ms)")
        plot_style.style_axis(ax)
    axes[0].set_ylabel("Mean absolute relative-power error")
    axes[1].legend(loc="upper left", fontsize=7)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_epoch_retention(quality, path):
    """Compare clean and reconstructable per-channel windows at 5 and 10 seconds."""
    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    plot_style.apply()
    if quality.empty:
        ax.set_title("No epoch-quality rows")
        plot_style.style_axis(ax)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return fig
    grouped = (
        quality.groupby(["subject_id", "condition", "epoch_seconds"], as_index=False)
        .agg(
            n_clean=("is_clean", "sum"),
            n_reconstructable=("structurally_reconstructable", "sum"),
        )
    )
    keys, labels = _recording_labels(grouped)
    x = np.arange(len(keys))
    width = 0.18
    series = [
        (5, "n_clean", -1.5, plot_style.CONDITION_COLORS["Baseline"], "Clean, 5 s"),
        (10, "n_clean", -0.5, plot_style.CONDITION_COLORS["Cut"], "Clean, 10 s"),
        (5, "n_reconstructable", 0.5, "#A8C3BE", "Reconstructable, 5 s (not accepted)"),
        (10, "n_reconstructable", 1.5, "#C5CEDD", "Reconstructable, 10 s (not accepted)"),
    ]
    for seconds, column, offset, color, label in series:
        heights = []
        for subject_id, condition in keys:
            match = grouped[
                (grouped["subject_id"] == subject_id)
                & (grouped["condition"] == condition)
                & (grouped["epoch_seconds"] == seconds)
            ]
            heights.append(float(match[column].iloc[0]) if not match.empty else 0.0)
        ax.bar(x + offset * width, heights, width=width, color=color, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Per-channel windows")
    ax.set_xlabel("Recording")
    ax.set_title("Clean windows and reconstructable windows, summed across channels")
    ax.legend(ncol=2, fontsize=8)
    plot_style.style_axis(ax)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_error_distribution(trials, path):
    """Trial RMSE by gap length and method, separately for each recording."""
    keys, labels = _recording_labels(trials) if not trials.empty else ([], [])
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.8), sharex=True, sharey=True)
    plot_style.apply()
    method_colors = {"linear": plot_style.IMPUTED, "pchip": plot_style.CONDITION_COLORS["Baseline"]}
    gap_ms = [gap_duration_ms(length) for length in GAP_LENGTHS_SAMPLES]
    for axis, key, label in zip(axes.ravel(), keys, labels):
        subject_id, condition = key
        part = trials[(trials["subject_id"] == subject_id) & (trials["condition"] == condition) & trials["success"]]
        data = []
        positions = []
        colors = []
        cursor = 0
        for _gap_length, duration in zip(GAP_LENGTHS_SAMPLES, gap_ms):
            for offset, method in enumerate(METHODS):
                values = part[
                    np.isclose(part["gap_length_ms"], duration) & (part["method"] == method)
                ]["rmse"].to_numpy(dtype=float)
                values = values[np.isfinite(values)]
                data.append(values if values.size else np.array([np.nan]))
                positions.append(cursor + offset * 0.35)
                colors.append(method_colors[method])
            cursor += 1
        box = axis.boxplot(
            data,
            positions=positions,
            widths=0.28,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
        )
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        axis.set_title(label)
        axis.set_xticks(np.arange(len(GAP_LENGTHS_SAMPLES)) + 0.17)
        axis.set_xticklabels([f"{duration:.0f}" for duration in gap_ms], rotation=45, ha="right")
        plot_style.style_axis(axis)
    for axis in axes.ravel()[len(keys):]:
        axis.axis("off")
    axes[0, 0].set_ylabel("RMSE")
    axes[1, 0].set_ylabel("RMSE")
    for axis in axes[1, :]:
        axis.set_xlabel("Gap duration (ms)")
    handles = [
        Patch(facecolor=method_colors["linear"], label="Linear"),
        Patch(facecolor=method_colors["pchip"], label="Local PCHIP"),
    ]
    axes[0, 2].legend(handles=handles, loc="upper left", fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def experiment_config(dataset):
    """Settings that define this run. Gap cutoffs here are design choices."""
    recordings = []
    for _, recording in _ordered_recordings(dataset):
        eeg = recording["eeg"]
        recordings.append({
            "subject_id": recording["subject_id"],
            "condition": recording["condition"],
            "source_file": recording["source_file"],
            "n_samples": int(len(eeg)),
            "n_channels": int(eeg.shape[1]),
            "duration_seconds": len(eeg) / SAMPLING_RATE_HZ,
        })
    return {
        "sampling_rate_hz": SAMPLING_RATE_HZ,
        "random_seed": RANDOM_SEED,
        "gap_lengths_samples": list(GAP_LENGTHS_SAMPLES),
        "gap_lengths_ms": [gap_duration_ms(length) for length in GAP_LENGTHS_SAMPLES],
        "exploratory_only_when_gap_samples_greater_than": EXPLORATORY_GAP_MIN_SAMPLES,
        "pchip_context_samples": PCHIP_CONTEXT_SAMPLES,
        "pchip_context_ms": gap_duration_ms(PCHIP_CONTEXT_SAMPLES),
        "max_trials_per_gap_length_per_recording": MAX_TRIALS,
        "epoch_seconds": list(EPOCH_SECONDS),
        "epoch_lengths_samples": {str(seconds): epoch_length_samples(seconds) for seconds in EPOCH_SECONDS},
        "placement_requires_finite_epoch_seconds": MIN_PLACEMENT_EPOCH_SECONDS,
        "welch": {
            "nperseg": WELCH_NPERSEG,
            "noverlap": WELCH_NOVERLAP,
            "frequency_resolution_hz": SAMPLING_RATE_HZ / WELCH_NPERSEG,
        },
        "frequency_bands_hz": {name: [low, high] for name, low, high in FREQUENCY_BANDS},
        "band_edge_rule": "A shared boundary belongs to the higher band. Gamma includes 40 Hz.",
        "epoch_std_ddof": EPOCH_STD_DDOF,
        "methods": list(METHODS),
        "additional_filter": False,
        "filter_note": (
            "Source CSV filenames indicate that the signals are already filtered. "
            "This experiment does not apply another filter."
        ),
        "epoch_definition": (
            "Windows are formed on each channel separately. "
            "Counts are not the joint-channel epochs used by prepare_recording."
        ),
        "error_summary_note": (
            "n_trials includes failed reconstructions. "
            "Mean, median, and interquartile range use successful finite scores."
        ),
        "recordings": recordings,
    }


def load_tables(results_dir=None):
    """Read the saved tables. Subject identifiers stay text, so 014 is not read as 14."""
    results_path = Path(results_dir) if results_dir is not None else RESULTS_DIR
    text_columns = {"subject_id": str}
    trials = pd.read_csv(results_path / "gap_trials.csv", dtype=text_columns)
    summary = pd.read_csv(results_path / "gap_summary.csv", dtype=text_columns)
    spectral = pd.read_csv(results_path / "spectral_preservation.csv", dtype=text_columns)
    quality = pd.read_csv(results_path / "epoch_quality.csv", dtype=text_columns)
    config = json.loads((results_path / "experiment_config.json").read_text())
    return {
        "trials": trials,
        "summary": summary,
        "spectral": spectral,
        "quality": quality,
        "config": config,
    }


def run_experiment(data_dir=None, results_dir=None, dataset=None, random_seed=RANDOM_SEED):
    """Run the gap experiment and write tables and figures under results_dir."""
    if dataset is None:
        dataset = eeg_analysis.load_recordings(data_dir or DATA_DIR, sampling_rate_hz=SAMPLING_RATE_HZ)
    if dataset["sampling_rate_hz"] != SAMPLING_RATE_HZ:
        raise ValueError(f"Expected sampling rate {SAMPLING_RATE_HZ}, got {dataset['sampling_rate_hz']}.")

    results_path = Path(results_dir) if results_dir is not None else RESULTS_DIR
    figure_path = results_path / "figures"
    results_path.mkdir(parents=True, exist_ok=True)
    figure_path.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(random_seed)
    trial_rows = []
    spectral_rows = []
    for _, recording in _ordered_recordings(dataset):
        eeg = recording["eeg"]
        cached = {channel: channel_values(eeg[channel]) for channel in eeg.columns}
        for gap_length in GAP_LENGTHS_SAMPLES:
            placements = select_placements(eeg, gap_length, rng, max_trials=MAX_TRIALS)
            for placement in placements:
                values = cached[placement["channel"]]
                trials, spectra = evaluate_placement(
                    values,
                    placement,
                    recording["subject_id"],
                    recording["condition"],
                    gap_length,
                )
                trial_rows.extend(trials)
                spectral_rows.extend(spectra)

    trials = pd.DataFrame(trial_rows)
    spectral = pd.DataFrame(spectral_rows)
    quality = epoch_quality_table(dataset)
    summary = summarize_trials(trials)
    config = experiment_config(dataset)
    config["random_seed"] = int(random_seed)

    trials.to_csv(results_path / "gap_trials.csv", index=False)
    summary.to_csv(results_path / "gap_summary.csv", index=False)
    spectral.to_csv(results_path / "spectral_preservation.csv", index=False)
    quality.to_csv(results_path / "epoch_quality.csv", index=False)
    (results_path / "experiment_config.json").write_text(json.dumps(config, indent=2))

    plot_reconstruction_example(dataset, trials, figure_path / "figure1_reconstruction_example.png")
    plot_error_by_gap_length(summary, figure_path / "figure2_rmse_by_gap_length.png")
    plot_spectral_preservation(spectral, figure_path / "figure3_spectral_preservation.png")
    plot_epoch_retention(quality, figure_path / "figure4_epoch_retention.png")
    plot_error_distribution(trials, figure_path / "figure5_error_distribution.png")

    return {
        "results_dir": str(results_path),
        "n_trial_rows": int(len(trials)),
        "n_placements": int(trials["trial_id"].nunique()) if not trials.empty else 0,
        "n_success": int(trials["success"].sum()) if not trials.empty else 0,
        "n_failure": int((~trials["success"]).sum()) if not trials.empty else 0,
        "config": config,
    }


if __name__ == "__main__":
    outcome = run_experiment()
    print(
        f"Wrote {outcome['n_trial_rows']} trial rows "
        f"({outcome['n_success']} successes, {outcome['n_failure']} failures) "
        f"to {outcome['results_dir']}"
    )
