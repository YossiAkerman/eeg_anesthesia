"""Synthetic checks for the observed-only EEG path."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter

import eeg_analysis as eeg


def _sine(n_samples, frequency=10.0, noise=0.0, seed=0):
    times = np.arange(n_samples) / eeg.SAMPLING_RATE_HZ
    values = np.sin(2 * np.pi * frequency * times)
    if noise:
        values = values + noise * np.random.default_rng(seed).normal(size=n_samples)
    return values


def _frame(n_samples=10000, n_channels=3, empty=()):
    data = {f"Ch{index + 1}": _sine(n_samples, frequency=8 + index, noise=0.05, seed=index) for index in range(n_channels)}
    frame = pd.DataFrame(data)
    for channel in empty:
        frame[channel] = np.nan
    return frame


def _dataset(recordings):
    return {"sampling_rate_hz": eeg.SAMPLING_RATE_HZ, "recordings": recordings}


def _recording(subject_id, condition, frame, name):
    return {
        "subject_id": subject_id,
        "condition": condition,
        "source_file": name,
        "eeg": frame,
    }


def test_bandpass_is_1_to_60_hz():
    expected = butter(4, [1, 60], btype="bandpass", fs=500, output="sos")
    assert np.allclose(eeg.bandpass_sos(), expected)
    assert not np.allclose(eeg.bandpass_sos(), butter(4, [1, 40], btype="bandpass", fs=500, output="sos"))


def test_short_run_is_not_filtered_and_cannot_enter_an_epoch():
    frame = pd.DataFrame({"Ch1": [1.0, 2.0, 3.0, 4.0, 5.0]})
    filtered, mask, info = eeg.bandpass_recording(frame)
    assert info["n_segments_too_short"] == 1
    assert info["n_segments_filtered"] == 0
    assert not mask["Ch1"].any()
    assert filtered["Ch1"].isna().all()

    original = _frame(5000, n_channels=1)
    blocked = original.copy()
    blocked.iloc[100:120, 0] = np.nan
    filtered, _, _ = eeg.bandpass_recording(blocked)
    report, epochs = eeg.prepare_recording(blocked, filtered, "014", "Baseline")
    assert epochs == []
    assert report.loc[0, "n_rejected_missing"] == 1
    assert report.loc[0, "status"] == "NOT READY"


def test_gap_in_one_channel_keeps_the_other_and_epochs_stay_on_the_grid():
    original = _frame(10000, n_channels=2)
    original.loc[100:110, "Ch1"] = np.nan
    original["Ch3"] = np.nan
    before = original.copy()
    filtered, _, _ = eeg.bandpass_recording(original)
    report, epochs = eeg.prepare_recording(original, filtered, "014", "Baseline")
    pd.testing.assert_frame_equal(original, before)

    accepted = {(epoch["channel"], epoch["start_sample"]) for epoch in epochs}
    assert ("Ch1", 0) not in accepted
    assert ("Ch2", 0) in accepted
    assert ("Ch2", 5000) in accepted
    assert ("Ch1", 5000) in accepted
    assert all(epoch["channel"] != "Ch3" for epoch in epochs)
    assert not report.loc[report["channel"] == "Ch3", "eligible"].iloc[0]

    for epoch in epochs:
        assert len(epoch["signal"]) == 5000
        assert epoch["start_sample"] % 5000 == 0
        assert epoch["end_sample"] == epoch["start_sample"] + 4999
        assert np.isfinite(epoch["signal"]).all()
        original_window = original[epoch["channel"]].iloc[epoch["start_sample"]:epoch["end_sample"] + 1]
        assert original_window.notna().all()
        assert report.loc[report["channel"] == epoch["channel"], "n_unused_fragment_samples"].iloc[0] == 0


def test_filled_samples_do_not_enter_primary_epochs():
    original = _frame(5000, n_channels=1)
    original.loc[100:110, "Ch1"] = np.nan
    gaps = pd.DataFrame({"subject_id": ["014"], "condition": ["Baseline"]})
    imputed, _, _ = eeg.impute_recording(original, gaps)
    assert imputed["Ch1"].iloc[100:111].notna().all()
    filtered, _, _ = eeg.bandpass_recording(imputed)
    _, epochs = eeg.prepare_recording(original, filtered, "014", "Baseline")
    assert epochs == []


def test_metrics_skip_nan_epochs_and_band_powers_sum():
    frequencies = np.arange(0, 60.5, 0.5)
    areas, total = eeg._band_powers_from_psd(frequencies, np.ones_like(frequencies))
    assert abs(total - 59) < 1e-8
    assert abs(areas["Delta"] - 3) < 1e-8
    assert abs(areas["Theta"] - 4) < 1e-8
    assert abs(areas["Alpha"] - 5) < 1e-8
    assert abs(areas["Beta"] - 17) < 1e-8
    assert abs(areas["Gamma"] - 10) < 1e-8
    assert abs(areas["HighGamma"] - 20) < 1e-8

    epoch = {
        "subject_id": "014",
        "condition": "Baseline",
        "channel": "Ch1",
        "start_sample": 0,
        "signal": _sine(5000, frequency=10),
    }
    bands, _ = eeg.welch_band_power([epoch])
    assert abs(bands["relative_power"].sum() - 1) < 1e-8
    assert abs(bands["absolute_power"].sum() - bands["total_power_1_60"].iloc[0]) < 1e-6

    broken = dict(epoch, signal=np.array([np.nan] * 5000))
    empty_bands, empty_spectra = eeg.welch_band_power([broken])
    assert empty_bands.empty and empty_spectra.empty
    assert eeg.lempel_ziv_complexity([broken]).empty
    assert eeg._lz_complexity([int(character) for character in "1001111011000010"]) == 6
    assert abs(eeg._normalized_lzc([int(character) for character in "1001111011000010"]) - 1.5) < 1e-12
    fano, _ = eeg.fano_factor([{
        "subject_id": "014",
        "condition": "Baseline",
        "start_sample": 0,
        "n_channels": 1,
        "channel_set_id": "Ch1",
        "data": pd.DataFrame({"Ch1": [np.nan] * 5000}),
    }])
    assert fano.empty


def test_empty_recording_is_not_ready_without_a_result():
    original = pd.DataFrame({
        "Ch1": np.full(5000, np.nan),
        "Ch2": np.full(5000, np.nan),
    })
    filtered, _, _ = eeg.bandpass_recording(original)
    report, epochs = eeg.prepare_recording(original, filtered, "014", "Baseline")
    assert epochs == []
    assert report["recording_status"].eq("NOT READY").all()
    dataset = _dataset({"014_Baseline": _recording("014", "Baseline", original, "014_baseline_filtered.csv")})
    multi, coverage = eeg.synchronized_multichannel_epochs(dataset, epochs)
    assert multi == []
    assert coverage.loc[0, "status"] == "NOT READY"
    fano, _ = eeg.fano_factor(multi, coverage)
    assert fano["fano_factor"].isna().all()
    assert fano.loc[0, "status"] == "NOT READY"


def test_multichannel_uses_one_channel_set_and_can_be_not_ready():
    recordings = {}
    for condition, filename in (
        ("Baseline", "014_baseline_filtered.csv"),
        ("IFT", "014_IFT_filtered.csv"),
        ("Cut", "014_surgery_filtered_labelled.csv"),
    ):
        frame = _frame(10000, n_channels=3)
        if condition == "Cut":
            frame["Ch3"] = np.nan
        recordings[f"014_{condition}"] = _recording("014", condition, frame, filename)
    dataset = _dataset(recordings)
    epochs = []
    for key, recording in recordings.items():
        filtered, _, _ = eeg.bandpass_recording(recording["eeg"])
        _, channel_epochs = eeg.prepare_recording(
            recording["eeg"], filtered, recording["subject_id"], recording["condition"]
        )
        epochs.extend(channel_epochs)
    multi, coverage = eeg.synchronized_multichannel_epochs(dataset, epochs)
    assert set(coverage["channel_set_id"]) == {"Ch1,Ch2"}
    assert all(epoch["channel_set_id"] == "Ch1,Ch2" for epoch in multi)
    assert all(list(epoch["data"].columns) == ["Ch1", "Ch2"] for epoch in multi)

    blocked = {}
    for condition, filename in (
        ("Baseline", "015_baseline_filtered.csv"),
        ("IFT", "015_IFT_filtered.csv"),
        ("Cut", "015_surgery_filtered_labelled.csv"),
    ):
        frame = _frame(10000, n_channels=2)
        frame.loc[:4999, "Ch1"] = np.nan
        frame.loc[5000:, "Ch2"] = np.nan
        blocked[f"015_{condition}"] = _recording("015", condition, frame, filename)
    blocked_dataset = _dataset(blocked)
    blocked_epochs = []
    for recording in blocked.values():
        filtered, _, _ = eeg.bandpass_recording(recording["eeg"])
        _, channel_epochs = eeg.prepare_recording(
            recording["eeg"], filtered, recording["subject_id"], recording["condition"]
        )
        blocked_epochs.extend(channel_epochs)
    multi, coverage = eeg.synchronized_multichannel_epochs(blocked_dataset, blocked_epochs)
    assert multi == []
    assert coverage["status"].eq("NOT READY").all()


def test_imputation_preserves_observed_samples_and_skips_distant_context():
    original = _frame(2000, n_channels=1)
    original.loc[800:1099, "Ch1"] = np.nan
    before = original.copy()
    gaps = pd.DataFrame({"subject_id": ["014"], "condition": ["Baseline"]})
    filled, log, summary = eeg.impute_recording(original, gaps)
    pd.testing.assert_frame_equal(original, before)
    observed = original["Ch1"].notna()
    assert np.allclose(filled.loc[observed, "Ch1"], original.loc[observed, "Ch1"])
    assert filled["Ch1"].iloc[800:1100].isna().all()
    assert summary["bridge_long_gaps"] is False
    assert log.loc[log["gap_length_samples"] == 300, "action"].iloc[0] == "skipped"
    assert log.loc[log["gap_length_samples"] == 300, "sample_status"].iloc[0] == "left missing"

    exploratory, exploratory_log, _ = eeg.impute_recording(original, gaps, bridge_long_gaps=True)
    assert np.allclose(exploratory.loc[observed, "Ch1"], original.loc[observed, "Ch1"])
    assert exploratory_log.loc[exploratory_log["gap_length_samples"] == 300, "action"].iloc[0] == "exploratory_bridge"

    distant = pd.Series(np.nan, index=range(260), dtype=float)
    distant.iloc[:100] = 1
    distant.iloc[200:] = 1
    estimate, action, _ = eeg._local_fill(distant.to_numpy(dtype=float), 100, 149)
    assert estimate is None
    assert action == "skipped"


def test_validation_is_deterministic_and_scores_the_gap_only():
    values = np.zeros(1010)
    values[500:510] = 50
    frame = pd.DataFrame({"Ch1": values, "Ch2": np.zeros(1010), "Ch3": np.zeros(1010), "Ch4": np.zeros(1010)})
    dataset = _dataset({"014_Baseline": _recording("014", "Baseline", frame, "014_baseline_filtered.csv")})
    first, _ = eeg.validate_reconstruction(dataset, gap_lengths=(10,), seed=42, max_channels=1, max_starts=1)
    second, _ = eeg.validate_reconstruction(dataset, gap_lengths=(10,), seed=42, max_channels=1, max_starts=1)
    pd.testing.assert_frame_equal(first, second)
    row = first.iloc[0]
    assert row["n_test_samples"] == 10
    assert row["gap_length_samples"] == 10
    assert row["rmse"] > 40
    assert "fit_r2" in first.columns
    assert "holdout_r2" in first.columns


def test_spectral_exponent_keeps_failed_or_narrow_ranges():
    epoch = {
        "subject_id": "014",
        "condition": "Baseline",
        "channel": "Ch1",
        "start_sample": 0,
        "signal": _sine(5000, frequency=10),
    }
    _, spectra = eeg.welch_band_power([epoch, dict(epoch, start_sample=5000)])
    fits, _ = eeg.spectral_exponent(spectra)
    assert set(fits["frequency_range"]) >= {"1-60 Hz", "1-40 Hz", "2-35 Hz"}
    assert fits["n_epochs"].eq(2).all()
    assert len(fits) == 5


def test_csv_bytes_stay_unchanged(tmp_path):
    source = tmp_path / "014_baseline_filtered.csv"
    frame = _frame(5000, n_channels=2)
    frame.to_csv(source, index=False)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    dataset = eeg.load_recordings(tmp_path)
    recording = dataset["recordings"]["014_Baseline"]
    filtered, _, _ = eeg.bandpass_recording(recording["eeg"])
    eeg.prepare_recording(recording["eeg"], filtered, "014", "Baseline")
    eeg.impute_recording(recording["eeg"], pd.DataFrame({"subject_id": ["014"], "condition": ["Baseline"]}))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert Path(source).exists()
