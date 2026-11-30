"""PocketRotor native dispatch evidence: caller-supplied ordered MoE events.

No model loading, runtime hooks, tensor reads, or routing modification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from .pocketrotor_trace import MAX_POCKETS, MAX_TRACE, replay

CAPTURE_SCHEMA = "PHISTREAM_NATIVE_DISPATCH_V1"
REPORT_SCHEMA = "PHISTREAM_NATIVE_DISPATCH_REPLAY_V1"
MAX_FILE = 16 * 1024**2


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", value)


def _fields(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("unexpected or missing fields")


def _manifest(manifest):
    _fields(manifest, ("checkpoint_sha256", "backend", "layers"))
    fingerprint = manifest["checkpoint_sha256"]
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("checkpoint SHA256 must be lowercase hex")
    if not _identifier(manifest["backend"]):
        raise ValueError("invalid backend identifier")
    layers = manifest["layers"]
    if not isinstance(layers, list) or not 1 <= len(layers) <= MAX_POCKETS:
        raise ValueError("invalid layer list")
    sizes, layout = {}, {}
    for layer in layers:
        _fields(layer, ("id", "top_k", "expert_bytes"))
        idx, k, weights = layer["id"], layer["top_k"], layer["expert_bytes"]
        if (type(idx) is not int or not 0 <= idx <= 999999 or idx in layout
                or not isinstance(weights, list)
                or not 1 <= len(weights) <= MAX_POCKETS
                or type(k) is not int or not 1 <= k <= len(weights)
                or len(sizes) + len(weights) > MAX_POCKETS):
            raise ValueError("invalid or oversized layer inventory")
        if layout and idx <= next(reversed(layout)):
            raise ValueError("layer IDs must be strictly increasing")
        for expert, size in enumerate(weights):
            if type(size) is not int or not 1 <= size <= 64 * 1024**3:
                raise ValueError("invalid expert byte count")
            sizes[f"L{idx}/E{expert}"] = size
        layout[idx] = (k, len(weights))
    return sizes, layout


def _group(events, layout, index):
    _fields(events, ("token", "layer", "experts"))
    layer_order = list(layout)
    token, layer, experts = events["token"], events["layer"], events["experts"]
    expected_layer = layer_order[index % len(layer_order)]
    if (type(token) is not int or token != index // len(layer_order)
            or type(layer) is not int or layer != expected_layer):
        raise ValueError("missing, duplicate, or out-of-order token/layer event")
    k, count = layout[layer]
    if (not isinstance(experts, list) or len(experts) != k
            or any(type(e) is not int or not 0 <= e < count for e in experts)
            or len(set(experts)) != k):
        raise ValueError("invalid native expert selection")
    return [f"L{layer}/E{expert}" for expert in experts]


class DispatchCapture:
    """Explicit single-sequence recorder. Observe native dispatch after selection.

    The caller supplies expert IDs in execution-request order, not sorted score
    order unless that is also dispatch order. No callback into the model.
    """

    def __init__(self, manifest, capture_id):
        _, self._layout = _manifest(manifest)
        if not _identifier(capture_id):
            raise ValueError("invalid capture ID")
        self._manifest = json.loads(json.dumps(manifest))
        self._id = capture_id
        self._events = []
        self._requests = 0

    def observe(self, token, layer, experts):
        if not isinstance(experts, (list, tuple)):
            raise ValueError("expert selection must be a list or tuple")
        event = dict(token=token, layer=layer, experts=list(experts))
        requests = _group(event, self._layout, len(self._events))
        if self._requests + len(requests) > MAX_TRACE:
            raise ValueError("capture request limit reached")
        self._events.append(event)
        self._requests += len(requests)

    def snapshot(self):
        if not self._events or len(self._events) % len(self._layout):
            raise ValueError("capture must contain complete token groups")
        return json.loads(json.dumps(dict(schema=CAPTURE_SCHEMA,
                                          capture_id=self._id,
                                          manifest=self._manifest,
                                          events=self._events)))


def compile_capture(capture):
    _fields(capture, ("schema", "capture_id", "manifest", "events"))
    if capture["schema"] != CAPTURE_SCHEMA or not _identifier(capture["capture_id"]):
        raise ValueError("invalid capture schema or ID")
    sizes, layout = _manifest(capture["manifest"])
    events = capture["events"]
    if (not isinstance(events, list) or not 1 <= len(events) <= MAX_TRACE
            or len(events) % len(layout)):
        raise ValueError("incomplete or oversized event list")
    requests = []
    for index, event in enumerate(events):
        requests.extend(_group(event, layout, index))
        if len(requests) > MAX_TRACE:
            raise ValueError("capture request limit reached")
    return sizes, requests


def compare(train, evaluate, budget):
    sizes, train_requests = compile_capture(train)
    eval_sizes, eval_requests = compile_capture(evaluate)
    if train["manifest"] != evaluate["manifest"] or sizes != eval_sizes:
        raise ValueError("captures must have identical model/backend/layout")
    if train["capture_id"] == evaluate["capture_id"]:
        raise ValueError("capture IDs must be distinct")
    if train["events"] == evaluate["events"]:
        raise ValueError("identical event streams are not a held-out comparison")
    result = replay(sizes, train_requests, eval_requests, budget)
    return dict(schema=REPORT_SCHEMA,
                manifest_sha256=_digest(train["manifest"]),
                train_sha256=_digest(train), evaluation_sha256=_digest(evaluate),
                capture_provenance="caller-declared-unverified",
                native_routing_modified=False, physical_io_measured=False,
                model_execution=False, production_promoted=False,
                replay=result)


def _read(path):
    with path.open("rb") as f:
        raw = f.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE:
        raise ValueError("capture file exceeds 16 MiB")
    return json.loads(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--evaluate", required=True, type=Path)
    parser.add_argument("--budget-bytes", required=True, type=int)
    args = parser.parse_args()
    result = compare(_read(args.train), _read(args.evaluate), args.budget_bytes)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
