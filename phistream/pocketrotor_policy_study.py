"""Freeze a residency window on calibration data; evaluate on another capture."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pocketrotor_dispatch import _read, _digest
from .pocketrotor_packed import analyze
from .pocketrotor_tiers import replay_tiers, _budget

PLAN_SCHEMA = "PHISTREAM_TIER_POLICY_PLAN_V1"
REPORT_SCHEMA = "PHISTREAM_TIER_POLICY_EVAL_V1"
WINDOWS = (1, 4, 16, 32, 64)
MAX_CALIBRATION_EVENTS = 10000


def calibrate(capture, hot_bytes, warm_bytes):
    """Fixed candidates, fixed equal-link-byte objective, deterministic tie break."""
    _budget(hot_bytes)
    _budget(warm_bytes)
    evidence = analyze(capture)
    if len(capture["events"]) > MAX_CALIBRATION_EVENTS:
        raise ValueError("calibration exceeds 10000 layer events")
    candidates = []
    for window in WINDOWS:
        recency, frequency = replay_tiers(capture, hot_bytes, warm_bytes, window)["runs"]
        candidates.append(dict(window=window,
                               total_link_bytes=frequency["total_logical_link_bytes"],
                               cold_to_host_bytes=frequency["cold_to_host_bytes"],
                               host_to_hot_bytes=frequency["host_to_hot_bytes"]))
    selected = min(candidates, key=lambda c: (c["total_link_bytes"], c["window"]))
    return dict(schema=PLAN_SCHEMA, calibration_sha256=evidence["capture_sha256"],
                calibration_events_sha256=_digest(capture["events"]),
                manifest_sha256=_digest(capture["manifest"]),
                calibration_id=capture["capture_id"], hot_bytes=hot_bytes,
                warm_bytes=warm_bytes, objective="equal_weight_total_logical_link_bytes",
                candidates=candidates, selected_window=selected["window"],
                recency_total_link_bytes=recency["total_logical_link_bytes"],
                production_promoted=False, physical_io_measured=False)


def evaluate(plan, calibration, held_out):
    """Recompute the frozen plan before scoring an untouched held-out capture.

    Recomputing checks internal consistency, not the time the plan was created.
    Never retune a window using evaluation data.
    """
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("invalid calibration plan")
    expected = calibrate(calibration, plan.get("hot_bytes"), plan.get("warm_bytes"))
    if _digest(plan) != _digest(expected):
        raise ValueError("calibration plan drift or tampering")
    evidence = analyze(held_out)
    if _digest(held_out["manifest"]) != expected["manifest_sha256"]:
        raise ValueError("held-out manifest differs from calibration")
    if (held_out["capture_id"] == expected["calibration_id"]
            or _digest(held_out["events"]) == expected["calibration_events_sha256"]):
        raise ValueError("reused calibration capture")
    # Reject exact contiguous copies of either full capture, ignoring token IDs.
    def sequence(capture):
        return [(e["layer"], tuple(e["experts"])) for e in capture["events"]]
    def contains(longer, shorter):
        # Linear-time KMP, avoiding quadratic scans on repetitive traces.
        prefix = [0] * len(shorter)
        j = 0
        for i in range(1, len(shorter)):
            while j and shorter[i] != shorter[j]:
                j = prefix[j - 1]
            if shorter[i] == shorter[j]:
                j += 1
            prefix[i] = j
        j = 0
        for item in longer:
            while j and item != shorter[j]:
                j = prefix[j - 1]
            if item == shorter[j]:
                j += 1
                if j == len(shorter):
                    return True
        return False
    a, b = sequence(calibration), sequence(held_out)
    if contains(a, b) or contains(b, a):
        raise ValueError("one capture is an exact contiguous copy of the other")

    report = replay_tiers(held_out, expected["hot_bytes"], expected["warm_bytes"],
                          expected["selected_window"])
    baseline, candidate = report["runs"]
    delta = {key: baseline[key] - candidate[key] for key in
             ("total_logical_link_bytes", "cold_to_host_bytes", "host_to_hot_bytes")}
    total = delta["total_logical_link_bytes"]
    outcome = ("LOWER_MODELED_BYTES" if total > 0 else
               "HIGHER_MODELED_BYTES" if total < 0 else "EQUAL_MODELED_BYTES")
    return dict(schema=REPORT_SCHEMA, plan_sha256=_digest(expected),
                calibration_sha256=expected["calibration_sha256"],
                held_out_sha256=evidence["capture_sha256"],
                selected_window=expected["selected_window"], outcome=outcome,
                baseline_minus_candidate_bytes=delta,
                both_links_nonworse=all(v >= 0 for v in delta.values()),
                independent_capture_verified=False, plan_timestamp_verified=False,
                physical_io_measured=False, model_execution=False,
                production_promoted=False, replay=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("calibrate")
    plan.add_argument("--capture", type=Path, required=True)
    plan.add_argument("--hot-bytes", type=int, required=True)
    plan.add_argument("--warm-bytes", type=int, required=True)
    run = sub.add_parser("evaluate")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--calibration", type=Path, required=True)
    run.add_argument("--held-out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "calibrate":
        result = calibrate(_read(args.capture), args.hot_bytes, args.warm_bytes)
    else:
        result = evaluate(_read(args.plan), _read(args.calibration), _read(args.held_out))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
