"""Show local PCHIP error on artificial EEG gaps.

Clean 2-second stretches are masked and reconstructed. The hidden samples are
used only for scoring. This module does not fill the research recordings.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

import eeg_analysis as eeg

GAP_LENGTHS = (1, 10, 50, 125, 250, 500)
CONTEXT_SAMPLES = 50
EPOCH_SAMPLES = 1000  # 2 s at 500 Hz; holds a 500-sample gap and 50 samples of context.
MAX_TRIALS = 20
SEED = 42


def _candidates(signal, length):
    """Non-overlapping finite 2-second epochs that can hold this gap and its context."""
    found = []
    gap_offset = (EPOCH_SAMPLES - length) // 2
    for channel in signal:
        values = signal[channel].to_numpy(dtype=float)
        for start, stop in eeg.true_runs(np.isfinite(values)):
            for epoch_start in range(start, stop - EPOCH_SAMPLES + 1, EPOCH_SAMPLES):
                found.append(dict(channel=channel, epoch_start=epoch_start, gap_offset=gap_offset,
                                  values=values[epoch_start:epoch_start + EPOCH_SAMPLES].copy()))
    return found


def _reconstruct(original, gap_offset, length):
    """Linear neighbors and local PCHIP. Neither method reads the masked samples."""
    masked = original.copy()
    gap = slice(gap_offset, gap_offset + length)
    masked[gap] = np.nan
    left, right = gap_offset - 1, gap_offset + length
    missing = np.arange(gap_offset, right)
    linear = pchip = None
    if left >= 0 and right < len(masked) and np.isfinite(masked[left]) and np.isfinite(masked[right]):
        linear = np.interp(missing, [left, right], [masked[left], masked[right]])
    left_idx = np.arange(max(0, gap_offset - CONTEXT_SAMPLES), gap_offset)
    right_idx = np.arange(right, min(len(masked), right + CONTEXT_SAMPLES))
    if (left_idx.size and right_idx.size and np.isfinite(masked[left_idx]).all()
            and np.isfinite(masked[right_idx]).all()):
        x = np.r_[left_idx, right_idx]
        estimate = np.asarray(PchipInterpolator(x, masked[x], extrapolate=False)(missing), dtype=float)
        if np.isfinite(estimate).all():
            pchip = estimate
    return linear, pchip, int(left_idx.size), int(right_idx.size)


def _scores(original, gap_offset, length, estimate):
    """RMSE, NRMSE against the epoch SD, and mean absolute relative-band change."""
    gap = slice(gap_offset, gap_offset + length)
    hidden = original[gap]
    error = estimate - hidden
    rmse = float(np.sqrt(np.mean(error**2)))
    scale = float(original.std(ddof=0))
    filled = original.copy()
    filled[gap] = estimate
    if not np.array_equal(filled[:gap_offset], original[:gap_offset]) or not np.array_equal(filled[gap.stop:], original[gap.stop:]):
        raise RuntimeError("Reconstruction changed an observed sample")
    original_bands, _ = eeg.welch_band_power([_epoch(original)])
    filled_bands, _ = eeg.welch_band_power([_epoch(filled)])
    band_error = float((filled_bands.set_index("band")["relative_power"]
                        - original_bands.set_index("band")["relative_power"]).abs().mean())
    return rmse, rmse / scale if scale else np.nan, band_error


def _epoch(values):
    return dict(subject_id="trial", condition="Baseline", start_sample=0,
                data=pd.DataFrame({"Ch1": values}))


def run_experiment(dataset, gap_lengths=GAP_LENGTHS, max_trials=MAX_TRIALS, seed=SEED):
    """Pair linear and local PCHIP on the same artificial gaps. Return trials, coverage, and one example."""
    fs = dataset["sampling_rate_hz"]
    rng = np.random.default_rng(seed)
    trials, coverage = [], []
    example = None
    for length in gap_lengths:
        for record in dataset["recordings"].values():
            candidates = _candidates(record["eeg"], length)
            order = rng.permutation(len(candidates))
            used_spans = []
            n_trials = 0
            for index in order:
                item = candidates[index]
                span = (item["channel"], item["epoch_start"], item["epoch_start"] + EPOCH_SAMPLES)
                if any(span[0] == old[0] and span[1] < old[2] and old[1] < span[2] for old in used_spans):
                    continue
                used_spans.append(span)
                n_trials += 1
                original = item["values"]
                gap_offset = item["gap_offset"]
                linear, pchip, n_left, n_right = _reconstruct(original, gap_offset, length)
                estimates = {"linear": linear, "pchip": pchip}
                if example is None and length == 250 and linear is not None and pchip is not None:
                    example = dict(subject_id=record["subject_id"], condition=record["condition"],
                                   channel=item["channel"], gap_samples=length,
                                   time=np.arange(EPOCH_SAMPLES) / fs, original=original,
                                   linear=_filled(original, gap_offset, linear),
                                   pchip=_filled(original, gap_offset, pchip),
                                   gap_start=gap_offset / fs, gap_end=(gap_offset + length) / fs)
                for method, estimate in estimates.items():
                    row = dict(subject_id=record["subject_id"], condition=record["condition"],
                               channel=item["channel"], gap_start=item["epoch_start"] + gap_offset,
                               gap_samples=length, gap_ms=1000 * length / fs, method=method,
                               success=estimate is not None, n_context_left=n_left, n_context_right=n_right,
                               rmse=np.nan, nrmse=np.nan, band_error=np.nan)
                    if estimate is not None:
                        row["rmse"], row["nrmse"], row["band_error"] = _scores(original, gap_offset, length, estimate)
                    trials.append(row)
                if n_trials == max_trials:
                    break
            coverage.append(dict(subject_id=record["subject_id"], condition=record["condition"],
                                 gap_samples=length, n_candidates=len(candidates), n_trials=n_trials))
    columns = ["subject_id", "condition", "channel", "gap_start", "gap_samples", "gap_ms", "method",
               "success", "n_context_left", "n_context_right", "rmse", "nrmse", "band_error"]
    return pd.DataFrame(trials, columns=columns), pd.DataFrame(coverage), example


def _filled(original, gap_offset, estimate):
    filled = original.copy()
    filled[gap_offset:gap_offset + len(estimate)] = estimate
    return filled


def summarize_trials(trials):
    """Median waveform and band-power error for each gap length and method."""
    return (trials.groupby(["gap_samples", "gap_ms", "method"], as_index=False)
            .agg(n=("success", "size"), n_success=("success", "sum"),
                 rmse_median=("rmse", "median"), nrmse_median=("nrmse", "median"),
                 band_error_median=("band_error", "median")))
