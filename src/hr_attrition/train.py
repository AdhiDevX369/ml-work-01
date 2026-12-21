"""Retrain the published model and write a trace of the run.

Usage: PYTHONPATH=src python -m hr_attrition.train
"""

from __future__ import annotations

import os
import time

import joblib
import sklearn

from hr_attrition.config import CURRENT_PATH, DATA_PATH, METRICS_PATH, RUNS, TRAIN_TRACE
from hr_attrition.pipeline import fit, load_table
from hr_attrition.tracing import Tracer, atomic_json, file_sha256, new_id

KEEP_RUNS = 3


def main() -> dict:
    run_id = new_id()
    tracer = Tracer(TRAIN_TRACE, run_id)
    started = time.perf_counter()
    try:
        with tracer.span("load"):
            frame = load_table()
        with tracer.span("fingerprint"):
            data_sha = file_sha256(DATA_PATH)
            data_bytes = DATA_PATH.stat().st_size
        with tracer.span("fit"):
            trained = fit(frame)
        summary = trained["summary"]
        bundle = trained["bundle"]
        bundle["run_id"] = run_id
        destination = _publish(run_id, bundle, summary, data_sha, data_bytes)
        digest = file_sha256(destination)
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        manifest = {
            "run_id": run_id,
            "model": f"runs/{run_id}/model.joblib",
            "sha256": digest,
            "threshold": summary["threshold"],
            "winner": summary["winner"],
            "data_name": DATA_PATH.name,
            "data_sha256": data_sha,
            "data_bytes": data_bytes,
            "test_f1": summary["test_f1"],
            "test_accuracy": summary["test_accuracy"],
            "duration_ms": duration_ms,
        }
        atomic_json(CURRENT_PATH, manifest)
        atomic_json(METRICS_PATH, {"run_id": run_id, **summary})
        tracer.event(
            "run",
            ok=True,
            winner=summary["winner"],
            threshold=summary["threshold"],
            test_f1=summary["test_f1"],
            test_accuracy=summary["test_accuracy"],
            test_roc_auc=summary["test_roc_auc"],
            sha256=digest,
            data_sha256=data_sha,
            rows=summary["rows"],
            duration_ms=duration_ms,
            sklearn=sklearn.__version__,
        )
        _prune_old_runs(run_id)
        print(
            f"run {run_id}  F1 {summary['test_f1']:.3f}  "
            f"accuracy {summary['test_accuracy']:.3f}  "
            f"threshold {summary['threshold']:.2f}  "
            f"{duration_ms / 1000:.1f}s"
        )
        return manifest
    except Exception:
        tracer.event("run", ok=False, duration_ms=round((time.perf_counter() - started) * 1000, 1))
        raise


def _publish(run_id: str, bundle: dict, summary: dict, data_sha: str, data_bytes: int) -> os.PathLike:
    folder = RUNS / run_id
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / "model.joblib"
    temporary = folder / "model.joblib.tmp"
    joblib.dump(bundle, temporary, compress=0)
    os.replace(temporary, destination)
    atomic_json(
        folder / "trace.json",
        {"run_id": run_id, "data_sha256": data_sha, "data_bytes": data_bytes, **summary},
    )
    return destination


def _prune_old_runs(keep: str) -> None:
    folders = sorted(path for path in RUNS.iterdir() if path.is_dir())
    for folder in folders[:-KEEP_RUNS]:
        if folder.name == keep:
            continue
        for child in folder.iterdir():
            child.unlink()
        folder.rmdir()


if __name__ == "__main__":
    main()
