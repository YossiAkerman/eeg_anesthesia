"""Write the regression baseline used by test_epoch_quality.py.

Run once from the project root, before changing the pipeline:
    python tests/make_baseline.py

It stores hashes of the imputed and filtered recordings, the gap logs, the
CSV file hashes, and metric tables for the fully observed recordings
(both baselines and 014 IFT). Those recordings have no reconstructed or
missing samples on their kept channels, so their epochs are the same under
the old and the new epoch selection.
"""

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import eeg_analysis as eeg

BASELINE_DIR = Path(__file__).resolve().parent / "baseline"
CLEAN_RECORDINGS = ("014_Baseline", "014_IFT", "015_Baseline")


def array_hash(frame):
    values = np.ascontiguousarray(frame.to_numpy(dtype=float))
    digest = hashlib.sha256(values.tobytes())
    digest.update(",".join(map(str, frame.columns)).encode())
    return digest.hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pipeline(data_dir=ROOT / "data"):
    dataset = eeg.load_recordings(data_dir)
    gap_summary, gap_details, fig = eeg.classify_missing_gaps(dataset)
    matplotlib.pyplot.close(fig)
    results = {}
    for record in gap_summary.itertuples(index=False):
        key = f"{record.subject_id}_{record.condition}"
        original = dataset["recordings"][key]["eeg"]
        rows = gap_details[
            (gap_details["subject_id"] == record.subject_id)
            & (gap_details["condition"] == record.condition)
        ]
        imputed, log, summary = eeg.impute_recording(original, rows)
        filtered, counts = eeg.bandpass_recording(imputed)
        results[key] = {
            "original": original,
            "imputed": imputed,
            "filtered": filtered,
            "log": log,
            "summary": summary,
            "filter_counts": counts,
        }
    return dataset, gap_details, results


def main():
    BASELINE_DIR.mkdir(exist_ok=True)
    dataset, gap_details, results = pipeline()

    hashes = {
        "csv": {path.name: file_hash(path) for path in sorted((ROOT / "data").glob("*.csv"))},
        "imputed": {key: array_hash(item["imputed"]) for key, item in results.items()},
        "filtered": {key: array_hash(item["filtered"]) for key, item in results.items()},
        "imputation_summary": {key: item["summary"] for key, item in results.items()},
        "filter_counts": {key: item["filter_counts"] for key, item in results.items()},
    }
    (BASELINE_DIR / "hashes.json").write_text(json.dumps(hashes, indent=2, default=str))

    logs = [item["log"] for item in results.values()]
    import pandas as pd

    pd.concat(logs, ignore_index=True).to_csv(BASELINE_DIR / "gap_logs.csv", index=False)

    epochs = []
    for key in CLEAN_RECORDINGS:
        item = results[key]
        subject_id, condition = key.split("_")
        prepared = eeg.prepare_recording(
            item["original"], item["imputed"], item["filtered"], subject_id, condition,
            epoch_seconds=5,
        )
        epochs.extend(prepared[1])

    bands, spectra = eeg.welch_band_power(epochs)
    fit, _ = eeg.spectral_exponent(spectra)
    lzc = eeg.lempel_ziv_complexity(epochs)
    fano, _ = eeg.fano_factor(epochs)
    keep = ["subject_id", "condition", "start_sample", "channel", "band", "absolute_power", "relative_power"]
    bands[keep].to_csv(BASELINE_DIR / "band_power.csv", index=False, float_format="%.17g")
    fit[["subject_id", "condition", "channel", "frequency_range", "exponent", "r_squared"]].to_csv(
        BASELINE_DIR / "exponents.csv", index=False, float_format="%.17g"
    )
    lzc[["subject_id", "condition", "start_sample", "channel", "lzc"]].to_csv(
        BASELINE_DIR / "lzc.csv", index=False, float_format="%.17g"
    )
    fano[["subject_id", "condition", "start_sample", "mean_event_count", "fano_factor"]].to_csv(
        BASELINE_DIR / "fano.csv", index=False, float_format="%.17g"
    )
    print(f"Baseline written to {BASELINE_DIR} ({len(epochs)} epochs)")


if __name__ == "__main__":
    main()
