"""R01 offline E5 receipt review; never loads a model or attests a runner."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from scripts.pocketrotor_e2 import analyze, _digest
from scripts.pocketrotor_e2_route_bridge import (
    MAX_FILE_BYTES, _no_duplicate, convert_capture, validate_capture,
)
from scripts.pocketrotor_e5_pilot import (
    SCHEMA, VERSION, MODEL_ID, MODEL_REVISION, EXPECTED_CHECKPOINT_SHA256,
    MAX_WEIGHT_BYTES, SPLIT_STEPS, PUBLIC_TEXT, _source,
    require_pinned_checkpoint_sha,
)

REVIEW_SCHEMA = "PHISTREAM_POCKETROTOR_E5_OFFLINE_REVIEW_V1"
NATIVE = "REAL_GRANITE_CLASSES_SYNTHETIC_CPU_PARITY"
PRETRAINED = "OPERATOR_REPORTED_REAL_PRETRAINED_GRANITE_NATIVE_ROUTING"
LAYERS = (0, 6, 12, 18, 23)
LIMITATIONS = [
    "Teacher-forced, short, public text. Not a held-out population benchmark.",
    "Actual router selections from a pretrained Granite model, not Qwen3.5.",
    "Checkpoint content hashed locally; independent model authenticity not attested.",
    "Cache replay is a simulation: prefetch is not implemented in pretrained runtime.",
    "Real throughput, transfers, energy and output improvements have not been established.",
]


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _equal(actual, expected):
    # JSON equality is type-sensitive (unlike Python's True == 1).
    return _digest(actual) == _digest(expected)


def _read_json(path):
    p = Path(path)
    _require(p.is_file() and not p.is_symlink(), "Require regular local receipt")
    with p.open("rb") as stream:
        raw = stream.read(MAX_FILE_BYTES + 1)
    _require(0 < len(raw) <= MAX_FILE_BYTES, "Receipt byte cap")
    def nonfinite(_):
        raise ValueError("Nonfinite JSON value")
    try:
        parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate,
                            parse_constant=nonfinite)
    except RecursionError as exc:
        raise ValueError("Excessive JSON nesting") from exc
    return parsed, sha256(raw).hexdigest()


def _check_capture(capture, *, source, layers, steps):
    checked = validate_capture(capture)
    _require(_equal(checked["source"], source), "E5 source identity mismatch")
    _require(checked["expert_count"] == 32 and checked["layers"] == list(range(layers))
             and checked["splits"] == list(steps) and _equal(checked["counts"], steps),
             "E5 topology or frozen split mismatch")
    # Do not sort or reroute the native selections. Require the frozen
    # sequential layer traversal recorded by the single-token Granite hook.
    expected_keys = [(split, step, layer) for split, count in steps.items()
                     for step in range(count) for layer in range(layers)]
    actual_keys = [(e["split"], e["step"], e["layer"]) for e in capture["events"]]
    _require(actual_keys == expected_keys and all(len(e["experts"]) == 8
             for e in capture["events"]), "E5 route order or top-k mismatch")
    return checked


def _check_holdout_reuse(checked):
    # Duplicate full-layer route sequences cannot prove token reuse: distinct
    # text can route alike. Conservatively hold such ambiguous evidence.
    sequences = {}
    for split in checked["splits"]:
        streams = checked["streams"][split]
        sequences[split] = [tuple(tuple(streams[layer][step])
                             for layer in checked["layers"])
                            for step in range(checked["counts"][split])]
    train = sequences["train"]
    same = sequences["same_family"]
    shifted = sequences["shifted"]
    _require(same != shifted, "HOLD: identical full-layer holdout route sequences")
    for sequence in (same, shifted):
        _require(not any(train[i:i + len(sequence)] == sequence
                         for i in range(len(train) - len(sequence) + 1)),
                 "HOLD: holdout repeats a complete training route span")


def _int_range(value, limit, label):
    _require(type(value) is int and 0 < value <= limit, label)
    return value


def _replay(capture, expert_bytes):
    per_layer = {}
    for layer in LAYERS:
        trace, manifest = convert_capture(capture, layer=layer, expert_bytes=expert_bytes,
                                          capacity_bytes=expert_bytes * 12, max_prefetch=1)
        results = analyze(trace)
        per_layer[str(layer)] = {
            "trace_sha256": manifest["e2_trace_canonical_sha256"],
            "holdouts": {name: {
                "lru": hold["results"]["lru"],
                "flat_markov": hold["results"]["flat-markov"],
                "nested_bubble": hold["results"]["nested-bubble"],
                "nested_total_bytes_vs_lru": hold["nested_total_bytes_vs_lru"],
                "nested_demand_bytes_vs_flat_markov": hold["nested_demand_bytes_vs_flat_markov"],
            } for name, hold in results["holdouts"].items()},
        }
    return per_layer


def review(report, capture):
    """Validate correspondence, never grant field authority.

    A caller who fabricates both receipts can pass consistency checks.
    Independent artifact provenance and the actual native route consumer
    execution remain outside this offline gate.
    """
    _require(isinstance(report, dict) and report.get("schema") == SCHEMA,
             "Unknown E5 receipt schema")
    status = report.get("status")
    if status == NATIVE:
        steps = {"train": 8, "same_family": 4, "shifted": 4}
        _check_capture(capture, source=_source("synthetic", "random-tiny-native-Granite",
                                               "0" * 64), layers=2, steps=steps)
        expected = {
            "schema": SCHEMA, "status": NATIVE,
            "native_library_executed": True, "pretrained_checkpoint_executed": False,
            "synthetic_weights": True, "native_router_experts_parity": True,
            "bitwise_output_parity": True, "expert_count": 32, "top_k": 8,
            "routed_layers": 2, "recorded_route_events": 32,
            "original_model_routing_unchanged": True,
            "actual_model_inference_speedup_proven": False, "cuda_used": False,
        }
        evidence_class = "RUNNER_DECLARED_NATIVE_LIBRARY_SYNTHETIC_WEIGHTS"
        replays = {}
        report_capture_hash_bound = False  # historical smoke schema has no hash
    elif status == PRETRAINED:
        opaque_sha = report.get("checkpoint_safetensors_sha256")
        require_pinned_checkpoint_sha(opaque_sha)
        weight_bytes = _int_range(report.get("checkpoint_weight_bytes_hashed"),
                                  MAX_WEIGHT_BYTES, "Checkpoint byte bound")
        expert_bytes = _int_range(report.get("expert_weight_bytes_per_layer_measured_from_params"),
                                  16 * 1024**2, "Declared expert byte bound")
        _require(expert_bytes * 32 * 24 <= weight_bytes,
                 "Declared expert weights exceed checkpoint size")
        steps = SPLIT_STEPS
        checked = _check_capture(capture, source=_source("operator_asserted_native",
                                  MODEL_ID + "@" + MODEL_REVISION, EXPECTED_CHECKPOINT_SHA256),
                                  layers=24, steps=steps)
        _check_holdout_reuse(checked)
        replays = _replay(capture, expert_bytes)
        expected = {
            "schema": SCHEMA, "status": PRETRAINED, "model_id": MODEL_ID,
            "pinned_revision": MODEL_REVISION, "transformers_version": VERSION,
            "checkpoint_safetensors_sha256": EXPECTED_CHECKPOINT_SHA256,
            "checkpoint_sha256_matches_pinned_hf_digest": True,
            "checkpoint_published_sha256": EXPECTED_CHECKPOINT_SHA256,
            "checkpoint_weight_bytes_hashed": weight_bytes,
            "expert_weight_bytes_per_layer_measured_from_params": expert_bytes,
            "native_router_consumer_parity": True, "bitwise_first_token_output_parity": True,
            "training_and_holdout_steps": steps, "native_layer_count": 24,
            "native_routed_experts": 32, "native_top_k": 8, "native_events": 1536,
            "source_capture_canonical_sha256": _digest(capture),
            "frozen_public_teacher_forced_text_only": True,
            "private_user_inputs_recorded": False,
            "model_outputs_or_token_ids_exported": False,
            "full_pretrained_model_executed_on_cpu": True,
            "real_gpu_weight_transfers_measured": False,
            "real_inference_speedup_proven": False,
            "runtime_source_independently_attested": False,
            "production_promoted": False,
            "per_layer_e2_replay_only": replays, "limitations": LIMITATIONS,
        }
        evidence_class = "RUNNER_DECLARED_PRETRAINED_NATIVE_CAPTURE_REPLAY_ONLY"
        report_capture_hash_bound = True
    else:
        raise ValueError("Unsupported E5 evidence class")
    _require(_equal(report, expected),
             "E5 receipt fields, labels, capture digest or replay results mismatch")
    return {
        "schema": REVIEW_SCHEMA,
        "status": "OFFLINE_RECEIPT_CONSISTENT_RUNNER_DECLARED_ONLY",
        "evidence_class": evidence_class,
        "field_acceptance": "HELD_FIELD",
        "source_authentication_verified": False,
        "native_execution_independently_verified": False,
        "original_checkpoint_bytes_verified_here": False,
        "holdout_token_identity_verified": False,
        "real_weight_transfer_performance_verified": False,
        "production_promoted": False,
        "model_execution": False,
        "authority": "NONE",
        "report_capture_hash_bound": report_capture_hash_bound,
        "report_canonical_sha256": _digest(report),
        "capture_canonical_sha256": _digest(capture),
        "native_events": len(capture["events"]),
        "replayed_trace_sha256": {layer: record["trace_sha256"]
                                  for layer, record in replays.items()},
        "frozen_public_input_sha256": ({split: sha256(text.encode()).hexdigest()
                                        for split, text in PUBLIC_TEXT.items()}
                                       if status == PRETRAINED else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, help="Existing E5 report JSON")
    parser.add_argument("--capture", required=True, help="Existing E5 capture JSON")
    args = parser.parse_args()
    try:
        _require(Path(args.report).resolve() != Path(args.capture).resolve(),
                 "Report and capture must be distinct")
        report, report_hash = _read_json(args.report)
        capture, capture_hash = _read_json(args.capture)
        result = review(report, capture)
    except (ValueError, OSError, RecursionError, TypeError) as exc:
        parser.exit(1, f"E5 REVIEW HOLD: {exc}\n")
    result["report_file_sha256"] = report_hash
    result["capture_file_sha256"] = capture_hash
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
