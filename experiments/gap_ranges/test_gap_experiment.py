"""Checks for the isolated gap experiment. They use synthetic signals."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

import gap_experiment


def _line(n_samples=6000):
    return np.linspace(-2.0, 3.0, n_samples)


def _dataset(n_samples=6000, n_channels=2, missing=None):
    columns = {}
    for index in range(n_channels):
        columns[f"Ch{index + 1}"] = _line(n_samples) + index
    frame = pd.DataFrame(columns)
    if missing is not None:
        for channel, start, end in missing:
            frame.loc[start:end - 1, channel] = np.nan
    return {
        "sampling_rate_hz": gap_experiment.SAMPLING_RATE_HZ,
        "recordings": {
            "014_Baseline": {
                "subject_id": "014",
                "condition": "Baseline",
                "source_file": "synthetic.csv",
                "eeg": frame,
                "other": pd.DataFrame(),
                "n_invalid_values": 0,
            }
        },
    }


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hashes():
    paths = [ROOT / "eeg_analysis.py", *sorted((ROOT / "data").glob("*.csv"))]
    return {path: _sha256(path) for path in paths}


def test_gap_duration_at_500_hz():
    assert gap_experiment.gap_duration_ms(1) == 2
    assert gap_experiment.gap_duration_ms(500) == 1000
    assert gap_experiment.epoch_length_samples(5) == 2500
    assert gap_experiment.epoch_length_samples(10) == 5000


def test_mask_keeps_observed_samples_and_hides_the_gap():
    values = _line()
    original = values.copy()
    masked = gap_experiment.mask_gap(values, 2000, 2010)
    assert np.array_equal(values, original)
    assert np.isnan(masked[2000:2010]).all()
    assert np.array_equal(masked[:2000], original[:2000])
    assert np.array_equal(masked[2010:], original[2010:])


def test_reconstructors_receive_nan_inside_the_gap_and_do_not_alter_it():
    values = _line()
    masked = gap_experiment.mask_gap(values, 2000, 2025)
    assert np.isnan(masked[2000:2025]).all()
    linear = gap_experiment.reconstruct_linear(masked, 2000, 2025)
    pchip = gap_experiment.reconstruct_pchip(masked, 2000, 2025)
    assert np.isnan(masked[2000:2025]).all()
    filled = masked.copy()
    filled[2000:2025] = linear
    assert np.allclose(filled[:2000], values[:2000])
    assert np.allclose(filled[2025:], values[2025:])
    filled[2000:2025] = pchip
    assert np.allclose(filled[:2000], values[:2000])
    assert np.allclose(filled[2025:], values[2025:])


def test_rmse_is_zero_when_reconstruction_matches_a_line():
    values = _line()
    masked = gap_experiment.mask_gap(values, 2000, 2010)
    for estimate in (
        gap_experiment.reconstruct_linear(masked, 2000, 2010),
        gap_experiment.reconstruct_pchip(masked, 2000, 2010),
    ):
        assert gap_experiment.root_mean_squared_error(values[2000:2010], estimate) == 0


def test_one_sample_correlation_is_undefined():
    assert np.isnan(gap_experiment.pearson_correlation(np.array([1.0]), np.array([1.0])))


def test_pchip_uses_only_the_local_context():
    start, end = 20, 24
    values = np.zeros(40)
    values[19] = 0.0
    values[24] = 10.0
    values[18] = 1000.0
    values[25] = -1000.0
    masked = gap_experiment.mask_gap(values, start, end)
    indices = gap_experiment.local_support_indices(masked, start, end, context=1)
    assert list(indices) == [19, 24]
    assert indices.min() >= start - 1
    assert indices.max() < end + 1
    local = gap_experiment.reconstruct_pchip(masked, start, end, context=1)
    expected = np.array([(sample - 19) / 5 * 10 for sample in range(start, end)])
    assert np.allclose(local, expected)
    wider = gap_experiment.reconstruct_pchip(masked, start, end, context=2)
    assert not np.allclose(local, wider)
    long_signal = _line(400)
    long_masked = gap_experiment.mask_gap(long_signal, 200, 210)
    default_indices = gap_experiment.local_support_indices(long_masked, 200, 210)
    assert default_indices.min() == 200 - gap_experiment.PCHIP_CONTEXT_SAMPLES
    assert default_indices.max() == 210 + gap_experiment.PCHIP_CONTEXT_SAMPLES - 1
    assert 200 - gap_experiment.PCHIP_CONTEXT_SAMPLES - 1 not in default_indices


def test_no_extrapolation_without_a_side_or_outside_the_support():
    values = _line(80)
    masked = gap_experiment.mask_gap(values, 0, 4)
    assert gap_experiment.reconstruct_linear(masked, 0, 4) is None
    assert gap_experiment.reconstruct_pchip(masked, 0, 4) is None
    masked = gap_experiment.mask_gap(values, 20, 24)
    indices = gap_experiment.local_support_indices(masked, 20, 24)
    assert indices[0] < 20
    assert indices[-1] >= 24
    spline = PchipInterpolator(indices, masked[indices], extrapolate=False)
    assert not np.isfinite(spline([indices[0] - 1])[0])
    estimate = gap_experiment.reconstruct_pchip(masked, 20, 24)
    assert np.all(np.isfinite(estimate))


def test_failures_remain_in_the_scored_rows():
    values = _line(5000)
    placement = {"channel": "Ch1", "gap_start": 0, "run_start": 0, "run_end": 5000}
    rows, spectral = gap_experiment.evaluate_placement(values, placement, "014", "Baseline", 5)
    assert spectral == []
    assert len(rows) == 2
    assert {row["method"] for row in rows} == {"linear", "pchip"}
    assert all(row["success"] is False for row in rows)
    assert all(row["failure_reason"] for row in rows)


def test_epoch_is_finite_and_has_the_required_length_before_masking():
    values = _line(6000)
    placement = {"channel": "Ch1", "gap_start": 3000, "run_start": 0, "run_end": 6000}
    rows, _spectral = gap_experiment.evaluate_placement(values, placement, "014", "Baseline", 10)
    assert all(row["success"] for row in rows)
    epoch_start = int(rows[0]["epoch_start_5s"])
    segment = values[epoch_start:epoch_start + 2500]
    assert segment.size == 2500
    assert np.isfinite(segment).all()
    assert epoch_start <= 3000 and epoch_start + 2500 >= 3010
    ten_start = int(rows[0]["epoch_start_10s"])
    ten = values[ten_start:ten_start + 5000]
    assert ten.size == 5000
    assert np.isfinite(ten).all()


def test_same_seed_repeats_placements_and_methods_share_gaps():
    frame = _dataset()["recordings"]["014_Baseline"]["eeg"]
    first = gap_experiment.select_placements(frame, 25, np.random.default_rng(42), max_trials=30)
    second = gap_experiment.select_placements(frame, 25, np.random.default_rng(42), max_trials=30)
    third = gap_experiment.select_placements(frame, 25, np.random.default_rng(0), max_trials=30)
    assert first == second
    assert first != third
    assert len(first) == 30
    for channel, rows in pd.DataFrame(first).groupby("channel"):
        starts = sorted(rows["gap_start"])
        assert all(right - left >= 25 for left, right in zip(starts, starts[1:]))
        del channel


def test_short_runs_are_not_used_as_five_second_epochs():
    frame = _dataset(n_samples=2000)["recordings"]["014_Baseline"]["eeg"]
    selected = gap_experiment.select_placements(frame, 10, np.random.default_rng(42))
    assert selected == []


def test_experiment_writes_paired_results_without_touching_sources(tmp_path):
    before = _source_hashes()
    outcome = gap_experiment.run_experiment(
        results_dir=tmp_path,
        dataset=_dataset(),
        random_seed=42,
    )
    after = _source_hashes()
    assert before == after
    trials = pd.read_csv(tmp_path / "gap_trials.csv")
    linear = set(trials.loc[trials["method"] == "linear", "trial_id"])
    pchip = set(trials.loc[trials["method"] == "pchip", "trial_id"])
    assert linear == pchip
    assert not trials.empty
    assert (tmp_path / "gap_summary.csv").exists()
    assert (tmp_path / "spectral_preservation.csv").exists()
    assert (tmp_path / "epoch_quality.csv").exists()
    assert (tmp_path / "experiment_config.json").exists()
    quality = pd.read_csv(tmp_path / "epoch_quality.csv")
    assert set(quality["epoch_length_samples"]) == {2500, 5000}
    repeated = gap_experiment.run_experiment(results_dir=tmp_path / "again", dataset=_dataset(), random_seed=42)
    repeated_trials = pd.read_csv(tmp_path / "again" / "gap_trials.csv")
    assert trials["trial_id"].tolist() == repeated_trials["trial_id"].tolist()
    assert outcome["n_failure"] == 0
    assert repeated["n_placements"] == outcome["n_placements"]


def test_epoch_quality_labels_clean_and_reconstructable_windows():
    values = np.ones(5000)
    values[100] = np.nan
    values[3000:3060] = np.nan
    frame = pd.DataFrame({"Ch1": values})
    dataset = _dataset(n_samples=5000, n_channels=1)
    dataset["recordings"]["014_Baseline"]["eeg"] = frame
    quality = gap_experiment.epoch_quality_table(dataset)
    five = quality[quality["epoch_seconds"] == 5].sort_values("epoch_start_sample")
    assert list(five["is_clean"]) == [False, False]
    assert list(five["structurally_reconstructable"]) == [True, True]
    assert list(five["longest_gap_samples"]) == [1, 60]
    assert bool(five["longest_gap_exceeds_50"].iloc[1])
    ten = quality[quality["epoch_seconds"] == 10]
    assert len(ten) == 1
    assert int(ten["n_gaps"].iloc[0]) == 2
    assert bool(ten["structurally_reconstructable"].iloc[0])
    assert int(ten["discarded_tail_samples"].iloc[0]) == 0

    empty = np.full(5000, np.nan)
    dataset["recordings"]["014_Baseline"]["eeg"] = pd.DataFrame({"Ch1": empty})
    empty_quality = gap_experiment.epoch_quality_table(dataset)
    assert not empty_quality["structurally_reconstructable"].any()
    assert not empty_quality["is_clean"].any()
