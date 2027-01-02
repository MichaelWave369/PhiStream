"""Fictional receipt mutations; no E5 pilot execution or model download."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from unittest.mock import patch

from scripts.pocketrotor_e2 import analyze, _digest
from scripts.pocketrotor_e2_route_bridge import CAPTURE_SCHEMA, convert_capture
from scripts.pocketrotor_e5_pilot import (
    SCHEMA, MODEL_ID, MODEL_REVISION, VERSION, EXPECTED_CHECKPOINT_SHA256,
)
from scripts.pocketrotor_e5_review import review, main, LIMITATIONS


def fixture(native=False):
    # Fabricated contents demonstrate that consistency is not provenance.
    layers = 2 if native else 24
    steps = (("train", 8), ("same_family", 4), ("shifted", 4)) if native else (
        ("train", 32), ("same_family", 16), ("shifted", 16))
    capture = {
        "schema": CAPTURE_SCHEMA, "expert_count": 32,
        "source": {
            "kind": "synthetic" if native else "operator_asserted_native",
            "runtime": f"transformers-{VERSION}-granite-native",
            "model_id": "random-tiny-native-Granite" if native else MODEL_ID + "@" + MODEL_REVISION,
            "checkpoint_sha256": "0" * 64 if native else EXPECTED_CHECKPOINT_SHA256,
            "route_semantics": "POST_NATIVE_ROUTER_SELECTED_EXPERT_IDS",
            "token_text_recorded": False,
        },
        "events": [
            {"split": split, "step": step, "layer": layer,
             "experts": [(step + 3 * layer + 7 * split_idx + i * (1 + 2 * split_idx)) % 32
                         for i in range(8)]}
            for split_idx, (split, count) in enumerate(steps)
            for step in range(count) for layer in range(layers)
        ],
    }
    report = {
        "schema": SCHEMA, "status": "REAL_GRANITE_CLASSES_SYNTHETIC_CPU_PARITY",
        "native_library_executed": True, "pretrained_checkpoint_executed": False,
        "synthetic_weights": True, "native_router_experts_parity": True,
        "bitwise_output_parity": True, "expert_count": 32, "top_k": 8,
        "routed_layers": 2, "recorded_route_events": 32,
        "original_model_routing_unchanged": True,
        "actual_model_inference_speedup_proven": False, "cuda_used": False,
    }
    if native:
        return report, capture
    report = {
        "schema": SCHEMA, "status": "OPERATOR_REPORTED_REAL_PRETRAINED_GRANITE_NATIVE_ROUTING",
        "model_id": MODEL_ID, "pinned_revision": MODEL_REVISION, "transformers_version": VERSION,
        "checkpoint_safetensors_sha256": EXPECTED_CHECKPOINT_SHA256,
        "checkpoint_sha256_matches_pinned_hf_digest": True,
        "checkpoint_published_sha256": EXPECTED_CHECKPOINT_SHA256,
        "checkpoint_weight_bytes_hashed": 2670000000,
        "expert_weight_bytes_per_layer_measured_from_params": 1048576,
        "native_router_consumer_parity": True, "bitwise_first_token_output_parity": True,
        "training_and_holdout_steps": dict(steps), "native_layer_count": 24,
        "native_routed_experts": 32, "native_top_k": 8, "native_events": 1536,
        "source_capture_canonical_sha256": _digest(capture),
        "frozen_public_teacher_forced_text_only": True,
        "private_user_inputs_recorded": False, "model_outputs_or_token_ids_exported": False,
        "full_pretrained_model_executed_on_cpu": True, "real_gpu_weight_transfers_measured": False,
        "real_inference_speedup_proven": False, "runtime_source_independently_attested": False,
        "production_promoted": False, "per_layer_e2_replay_only": {},
        "limitations": list(LIMITATIONS),
    }
    for layer in (0, 6, 12, 18, 23):
        trace, meta = convert_capture(
            capture, layer=layer, expert_bytes=1048576, capacity_bytes=12*1048576, max_prefetch=1)
        held = {}
        for name, entry in analyze(trace)["holdouts"].items():
            held[name] = {"lru": entry["results"]["lru"],
                          "flat_markov": entry["results"]["flat-markov"],
                          "nested_bubble": entry["results"]["nested-bubble"],
                          "nested_total_bytes_vs_lru": entry["nested_total_bytes_vs_lru"],
                          "nested_demand_bytes_vs_flat_markov": entry["nested_demand_bytes_vs_flat_markov"]}
        report["per_layer_e2_replay_only"][str(layer)] = {
            "trace_sha256": meta["e2_trace_canonical_sha256"], "holdouts": held}
    return report, capture


class E5ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.capture = fixture()

    def pair(self):
        return deepcopy(self.report), deepcopy(self.capture)

    def test_fictional_pretrained_shaped_receipt_never_grants_authority(self):
        report, capture = self.pair()
        result = review(report, capture)
        self.assertEqual(result["field_acceptance"], "HELD_FIELD")
        self.assertEqual(result["authority"], "NONE")
        self.assertFalse(result["native_execution_independently_verified"])
        self.assertFalse(result["source_authentication_verified"])
        self.assertEqual(set(result["replayed_trace_sha256"]), {"0","6","12","18","23"})
        self.assertEqual(report, self.report)
        self.assertEqual(capture, self.capture)

    def test_native_smoke_cannot_promote(self):
        report, capture = fixture(True)
        result = review(report, capture)
        self.assertEqual(result["evidence_class"], "RUNNER_DECLARED_NATIVE_LIBRARY_SYNTHETIC_WEIGHTS")
        self.assertFalse(result["report_capture_hash_bound"])
        self.assertEqual(result["replayed_trace_sha256"], {})
        report["pretrained_checkpoint_executed"] = True
        with self.assertRaises(ValueError):
            review(report, capture)

    def test_report_mutations(self):
        cases = {
            "pinned_revision": "0"*40, "transformers_version": "9.9.9",
            "checkpoint_safetensors_sha256": "0"*64, "checkpoint_published_sha256": "0"*64,
            "checkpoint_sha256_matches_pinned_hf_digest": 1,
            "runtime_source_independently_attested": True, "real_inference_speedup_proven": True,
            "real_gpu_weight_transfers_measured": True, "production_promoted": True,
            "native_router_consumer_parity": False, "bitwise_first_token_output_parity": False,
            "native_top_k": True, "native_layer_count": 23,
            "checkpoint_weight_bytes_hashed": 1,
            "expert_weight_bytes_per_layer_measured_from_params": 0,
            "training_and_holdout_steps": {"train":32,"same_family":16,"shifted":15},
            "source_capture_canonical_sha256": "1"*64,
            "limitations": ["SPEEDUP CERTIFIED"], "unexpected": True,
        }
        for key, value in cases.items():
            with self.subTest(key=key):
                report, capture = self.pair()
                report[key] = value
                with self.assertRaises(ValueError):
                    review(report, capture)

    def test_changed_order_or_incomplete_events(self):
        for mode in ("missing", "ids", "layer_order", "topk", "split", "source", "expert_count"):
            with self.subTest(mode=mode):
                report, capture = self.pair()
                events = capture["events"]
                if mode == "missing": events.pop()
                if mode == "ids": events[0]["experts"].reverse()
                if mode == "layer_order": events[0], events[1] = events[1], events[0]
                if mode == "topk": events[0]["experts"].pop()
                if mode == "split": events[-1]["split"] = "unknown"
                if mode == "source": capture["source"]["runtime"] = "wrong"
                if mode == "expert_count": capture["expert_count"] = 31
                with self.assertRaises(ValueError):
                    review(report, capture)

    def test_reused_holdout_even_with_rehashed_capture(self):
        for origin in (0, 32*24):
            report, capture = self.pair()
            for i in range(16*24):
                capture["events"][48*24+i]["experts"] = list(capture["events"][origin+i]["experts"])
            report["source_capture_canonical_sha256"] = _digest(capture)
            with self.assertRaisesRegex(ValueError, "HOLD:"):
                review(report, capture)

    def test_replay_digest_and_all_metrics_must_match(self):
        for layer in ("0","6","12","18","23"):
            for split in ("same_family","shifted"):
                report, capture = self.pair()
                report["per_layer_e2_replay_only"][layer]["holdouts"][split]["nested_total_bytes_vs_lru"] += 1
                with self.assertRaises(ValueError):
                    review(report, capture)
        report, capture = self.pair()
        report["per_layer_e2_replay_only"]["23"]["trace_sha256"] = "a"*64
        with self.assertRaises(ValueError):
            review(report, capture)

    def test_cli_hashes_inputs_and_no_mutation(self):
        report, capture = fixture(True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r, c = root/"report.json", root/"capture.json"
            r.write_text(json.dumps(report), encoding="utf-8")
            c.write_text(json.dumps(capture), encoding="utf-8")
            before = (r.read_bytes(), c.read_bytes())
            out = StringIO()
            with patch("sys.argv", ["review", "--report", str(r), "--capture", str(c)]), redirect_stdout(out):
                main()
            result = json.loads(out.getvalue())
            self.assertEqual(result["field_acceptance"], "HELD_FIELD")
            self.assertRegex(result["report_file_sha256"], "^[0-9a-f]{64}$")
            self.assertEqual(before, (r.read_bytes(), c.read_bytes()))
            for bad in ('{"a":1,"a":2}', '{"a":NaN}', '['*2000 + ']'*2000, " "* (2*1024**2+1)):
                r.write_text(bad, encoding="utf-8")
                with patch("sys.argv", ["review", "--report", str(r), "--capture", str(c)]), redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        main()
                    self.assertEqual(exc.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
