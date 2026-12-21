"""Load the published model once, check its hash, score one employee."""

from __future__ import annotations

import json
import math
import threading
import time

import joblib
import pandas as pd

from hr_attrition.config import CURRENT_PATH, MODELS, PREDICT_TRACE
from hr_attrition.tracing import Tracer, file_sha256, new_id, safe_under

_LOCK = threading.Lock()
_STATE: dict | None = None
_TRACES = Tracer(PREDICT_TRACE, run_id="serve", rotate_bytes=2_000_000)


def resolve_model(relative: str):
    return safe_under(MODELS, relative, ".joblib")


def validate(payload: dict, bundle: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("body must be an object")
    if len(payload) > 64:
        raise ValueError("too many fields")
    allowed = set(bundle["numeric"]) | set(bundle["categorical"])
    if set(payload) - allowed:
        raise ValueError("unknown field")
    if allowed - set(payload):
        raise ValueError("missing field")
    clean = {}
    for col in bundle["numeric"]:
        value = payload[col]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{col} must be a number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{col} must be finite")
        span = bundle["ranges"][col]
        if number < span["min"] or number > span["max"]:
            raise ValueError(f"{col} is outside the trained range")
        if col == "uses_ai_tools_at_work" and number not in (0.0, 1.0):
            raise ValueError("uses_ai_tools_at_work must be 0 or 1")
        clean[col] = number
    for col in bundle["categorical"]:
        value = payload[col]
        if not isinstance(value, str):
            raise ValueError(f"{col} must be text")
        text = value.strip()
        if len(text) > 60 or text not in bundle["choices"][col]:
            raise ValueError(f"{col} is not a known level")
        clean[col] = text
    return clean


def public_view() -> dict:
    state = _runtime()
    bundle = state["bundle"]
    return {
        "run_id": state["run_id"],
        "threshold": state["threshold"],
        "winner": bundle["winner"],
        "test": bundle["test"],
        "numeric": list(bundle["numeric"]),
        "categorical": list(bundle["categorical"]),
        "choices": bundle["choices"],
        "ranges": bundle["ranges"],
        "accuracy_up": bundle.get("accuracy_up"),
        "example_leaver": bundle.get("example_leaver") or {},
        "example_stayer": bundle.get("example_stayer") or {},
    }


def predict(payload: dict, *, record: bool = True) -> dict:
    trace_id = new_id().split("-", 1)[1]
    started = time.perf_counter()
    status = "ok"
    result: dict | None = None
    try:
        result = _score(payload)
        result["trace_id"] = trace_id if record else None
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return result
    except ValueError:
        status = "rejected"
        raise
    except Exception:
        status = "error"
        raise
    finally:
        if record:
            _TRACES.event(
                "predict",
                trace_id=trace_id,
                status=status,
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
                run_id=None if result is None else result["run_id"],
                attrition=None if result is None else result["attrition"],
                probability=None if result is None else result["probability"],
            )


def explain(payload: dict, top: int = 5) -> list[dict]:
    """Rank the fields that move this employee's risk the most.

    Each field is swapped, one at a time, for the value a typical employee who
    stays has, and the model is asked again. The change in probability is that
    field's effect: positive means the field pushes this employee towards leaving.
    """
    state = _runtime()
    bundle = state["bundle"]
    clean = validate(payload, bundle)
    reference = dict(bundle.get("example_stayer") or {})
    for col in bundle["numeric"]:
        reference.setdefault(col, bundle["ranges"][col]["median"])
    for col in bundle["categorical"]:
        reference.setdefault(col, bundle["choices"][col][0])
    columns = state["columns"]
    rows = [clean]
    changed = []
    for col in columns:
        if reference[col] != clean[col]:
            rows.append({**clean, col: reference[col]})
            changed.append(col)
    if not changed:
        return []
    frame = pd.DataFrame(rows, columns=columns)
    probabilities = state["model"].predict_proba(frame)[:, 1]
    effects = [
        {"field": col, "value": clean[col], "typical": reference[col], "effect": float(probabilities[0] - probabilities[i + 1])}
        for i, col in enumerate(changed)
    ]
    effects = [item for item in effects if abs(item["effect"]) >= 0.005]
    effects.sort(key=lambda item: abs(item["effect"]), reverse=True)
    return effects[:top]


def _score(payload: dict) -> dict:
    state = _runtime()
    clean = validate(payload, state["bundle"])
    columns = state["columns"]
    frame = pd.DataFrame([{col: clean[col] for col in columns}], columns=columns)
    probability = float(state["model"].predict_proba(frame)[0, 1])
    leave = probability >= state["threshold"]
    return {
        "run_id": state["run_id"],
        "probability": round(probability, 6),
        "attrition": "Yes" if leave else "No",
        "threshold": state["threshold"],
    }


def _runtime() -> dict:
    global _STATE
    if not CURRENT_PATH.is_file():
        raise RuntimeError("model is not available")
    manifest = json.loads(CURRENT_PATH.read_text(encoding="utf-8"))
    if _STATE is not None and _matches(_STATE, manifest):
        return _STATE
    with _LOCK:
        if _STATE is not None and _matches(_STATE, manifest):
            return _STATE
        try:
            path = resolve_model(manifest["model"])
            digest = file_sha256(path)
            if digest != manifest.get("sha256"):
                raise RuntimeError("model is not available")
            bundle = joblib.load(path)
            if bundle.get("run_id") != manifest.get("run_id"):
                raise RuntimeError("model is not available")
            if abs(float(bundle["threshold"]) - float(manifest["threshold"])) > 1e-9:
                raise RuntimeError("model is not available")
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError("model is not available") from exc
        _STATE = {
            "run_id": manifest["run_id"],
            "sha256": manifest.get("sha256"),
            "threshold": float(bundle["threshold"]),
            "model": bundle["model"],
            "bundle": bundle,
            "columns": list(bundle["numeric"]) + list(bundle["categorical"]),
        }
        return _STATE


def _matches(state: dict, manifest: dict) -> bool:
    return (
        state["run_id"] == manifest.get("run_id")
        and state.get("sha256") == manifest.get("sha256")
        and abs(state["threshold"] - float(manifest.get("threshold", -1))) < 1e-9
    )
