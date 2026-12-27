"""Read-only R001 recording adapter. No training, model loading or live authority."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import stat

SCHEMA = "bounceforge.event.v1"
STATUS = "bounceforge.construct.snapshot.v1"
MAX_EVENTS_BYTES = 20_000_000
MAX_JSON_BYTES = 1_000_000
MAX_LINE = 4096
ARMS = ("baseline", "anc")
HEX = re.compile(r"[0-9a-f]{64}\Z")
RUN = re.compile(r"run-[0-9a-f]{12}\Z")
METRICS = ("train_loss", "train_accuracy", "holdout_loss", "holdout_accuracy")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bounded_bytes(path, limit):
    # Operator-selected quiescent local directory; no concurrent-writer
    # hardening or arbitrary-archive sandbox claimed.
    require(not path.is_symlink() and stat.S_ISREG(path.stat().st_mode),
            "expected regular non-symlink file")
    require(path.stat().st_size <= limit, "file size limit exceeded")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    require(len(data) <= limit, "file size limit exceeded")
    return data


def json_object(raw):
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out, "duplicate JSON key")
            out[k] = v
        return out

    def bad_constant(_):
        raise ValueError("nonfinite JSON constant")

    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs,
                     parse_constant=bad_constant)
    require(type(obj) is dict, "expected JSON object")
    return obj


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def hex_digest(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def number(value, low=0, high=1e12):
    return type(value) in (int, float) and low <= value <= high and math.isfinite(value)


def schedule(steps, every):
    points = list(range(every, steps + 1, every))
    if points[-1] != steps:
        points.append(steps)
    for arm in ARMS:
        yield arm, "genesis", 0
        yield arm, "ingestion", None
        yield arm, "verification", 0
        for step in points:
            yield arm, "adaptation", step
            yield arm, "verification", step
        yield arm, "crystallization", steps
        yield arm, "emergence", steps


def inspect_recording(root):
    """Return an allowlisted projected snapshot, never executable instructions."""
    root = Path(root)
    require(root.is_dir() and not root.is_symlink() and RUN.fullmatch(root.name),
            "select a generated run-<12 hex> directory")
    cfg_bytes = bounded_bytes(root / "config.json", MAX_JSON_BYTES)
    data_bytes = bounded_bytes(root / "dataset.json", MAX_JSON_BYTES)
    events_bytes = bounded_bytes(root / "events.jsonl", MAX_EVENTS_BYTES)
    receipt = json_object(bounded_bytes(root / "receipt.json", MAX_JSON_BYTES))
    cfg = json_object(cfg_bytes)
    require(receipt.get("schema") == "bounceforge.receipt.v1"
            and receipt.get("run_id") == root.name
            and receipt.get("authority") == "RESEARCH_ONLY_NOT_A_RELEASE",
            "receipt identity mismatch")
    require(receipt.get("status") in ("INCOMPLETE", "COMPLETED_LOCAL_EXPERIMENT"),
            "unknown receipt status")
    complete = receipt["status"] == "COMPLETED_LOCAL_EXPERIMENT"
    require(receipt.get("config_sha256") == digest(cfg_bytes)
            and receipt.get("dataset_sha256") == digest(data_bytes),
            "config or dataset digest mismatch")
    require(cfg.get("schema") == "bounceforge.config.v1" and cfg.get("device") == "CPU"
            and cfg.get("dtype") == "float64" and cfg.get("embedding") == 16,
            "unsupported R001 config")
    steps, every, hidden = (cfg.get(k) for k in ("steps", "every", "hidden"))
    require(integer(steps, 1, 10000) and integer(every, 1, steps)
            and integer(hidden, 1, 128), "config progress limits")
    parameters = 14*16 + 21*hidden + hidden*hidden + hidden + hidden*9 + 9
    expected = list(schedule(steps, every))
    # The writer flushes each newline-terminated event. A final uncommitted
    # fragment is excluded only for incomplete receipts.
    lines = events_bytes.split(b"\n")
    fragment = lines.pop()
    require(not fragment or (not complete and len(fragment) <= MAX_LINE),
            "unterminated event")
    require(len(lines) <= len(expected), "too many events")
    state = {arm: {"stage": "NOT_OBSERVED", "step": None, "latest_metrics": None,
                   "first_metrics": None, "initial_sha256": None, "final_sha256": None}
             for arm in ARMS}
    last_elapsed = 0
    for raw, (arm, stage, step) in zip(lines, expected):
        require(0 < len(raw) <= MAX_LINE, "event line size")
        e = json_object(raw)
        require(e.get("schema") == SCHEMA and e.get("run_id") == root.name
                and e.get("arm") == arm and e.get("stage") == stage,
                "invalid event identity or transition")
        require(number(e.get("elapsed_s"), last_elapsed), "invalid elapsed time")
        last_elapsed = e["elapsed_s"]
        fields = {"schema", "run_id", "arm", "stage", "elapsed_s"}
        if step is not None:
            fields.add("step")
            require(integer(e.get("step"), step, step), "invalid event step")
        s = state[arm]
        if stage == "genesis":
            fields.update(("parameters", "weight_sha256"))
            require(integer(e.get("parameters"), parameters, parameters)
                    and hex_digest(e.get("weight_sha256")), "invalid genesis")
            s["initial_sha256"] = e["weight_sha256"]
            if arm == "anc":
                require(s["initial_sha256"] == state["baseline"]["initial_sha256"],
                        "initial checkpoint digests differ")
        elif stage == "ingestion":
            fields.update(("train_rows", "holdout_rows", "dataset_sha256"))
            require(integer(e.get("train_rows"), 260, 260)
                    and integer(e.get("holdout_rows"), 64, 64)
                    and e.get("dataset_sha256") == receipt["dataset_sha256"],
                    "invalid ingestion")
        elif stage == "adaptation":
            fields.update(("batch_loss", "gradient_norm"))
            require(number(e.get("batch_loss")) and number(e.get("gradient_norm")),
                    "invalid adaptation metrics")
        elif stage == "verification":
            fields.update(METRICS)
            require(all(number(e.get(k), 0, 1 if k.endswith("accuracy") else 1e12)
                        for k in METRICS), "invalid verification metrics")
            if step:
                fields.add("gradient_norm")
                require(number(e.get("gradient_norm")), "invalid gradient norm")
            metrics = {k: e[k] for k in ("step", *METRICS)}
            if step:
                metrics["gradient_norm"] = e["gradient_norm"]
            if step == 0:
                s["first_metrics"] = metrics
            s["latest_metrics"] = metrics
        elif stage == "crystallization":
            fields.add("weight_sha256")
            require(hex_digest(e.get("weight_sha256")), "invalid final digest")
            s["final_sha256"] = e["weight_sha256"]
        elif stage == "emergence":
            fields.add("status")
            require(e.get("status") == "RESEARCH_CANDIDATE", "invalid candidate state")
        require(set(e) == fields, "unexpected or missing event field")
        s["stage"] = stage
        if step is not None:
            s["step"] = step

    recorded = receipt.get("arms")
    require(type(recorded) is dict and set(recorded) <= set(ARMS)
            and ("anc" not in recorded or "baseline" in recorded), "invalid receipt arms")
    for arm, evidence in recorded.items():
        s = state[arm]
        require(type(evidence) is dict and s["stage"] == "emergence"
                and evidence.get("parameters") == parameters
                and evidence.get("initial_sha256") == s["initial_sha256"]
                and evidence.get("weights_sha256") == s["final_sha256"]
                and evidence.get("initial") == s["first_metrics"]
                and evidence.get("final") == s["latest_metrics"],
                "receipt does not match recorded arm")
    if complete:
        require(not fragment and len(lines) == len(expected)
                and set(recorded) == set(ARMS)
                and receipt.get("events_sha256") == digest(events_bytes),
                "completed receipt does not bind complete event stream")
    return {"schema": STATUS, "run_id": root.name,
            "status": "RECORDED_COMPLETE_HASH_BOUND" if complete else "RECORDED_INCOMPLETE",
            "source": "OPERATOR_SELECTED_LOCAL_RECORDING",
            "authority": "RESEARCH_ONLY_NOT_A_RELEASE",
            "live_state": "UNKNOWN", "training_started_by_bridge": False,
            "checkpoint_contents_verified": False, "hardware_attested": False,
            "event_count": len(lines), "expected_event_count": len(expected),
            "uncommitted_fragment": bool(fragment), "last_elapsed_s": last_elapsed if lines else None,
            "planned_steps_per_arm": steps, "arms": state}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_recording(args.run), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        # Never echo file contents or untrusted paths into the host UI.
        parser.exit(2, f"Recording rejected ({type(exc).__name__}).\n")


if __name__ == "__main__":
    main()
