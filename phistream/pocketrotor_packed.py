"""Observe packed MoE selection sets, never infer physical dispatch order."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

import torch

from .pocketrotor_dispatch import _manifest, _identifier, _group
from .pocketrotor_trace import MAX_TRACE

SCHEMA = "PHISTREAM_PACKED_SELECTION_V1"


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _check_module(module, sizes, count):
    if not isinstance(module, torch.nn.Module) or module.training:
        raise ValueError("expected caller-owned evaluation-mode packed module")
    if type(getattr(module, "num_experts", None)) is not int or module.num_experts != count:
        raise ValueError("expert count mismatch")
    gate = getattr(module, "gate_up_proj", None)
    down = getattr(module, "down_proj", None)
    if (not all(isinstance(t, torch.Tensor) and t.ndim == 3
                and t.layout == torch.strided and t.is_floating_point()
                and t.shape[0] == count and not t.is_meta
                for t in (gate, down))
            or gate.shape[1] != 2 * down.shape[2]
            or gate.shape[2] != down.shape[1]
            or min(gate.shape[1:]) < 1):
        raise ValueError("unsupported packed floating-point expert layout")
    logical = (gate.numel() * gate.element_size()
               + down.numel() * down.element_size()) // count
    if any(size != logical for size in sizes):
        raise ValueError("manifest logical expert bytes mismatch")


class PackedSelectionObserver:
    """One synchronous single-token forward per step, exclusive eager instance.

    Captures only the selected expert set at the module input boundary.
    Does not inspect or modify weight values or change model routing.
    """

    def __init__(self, manifest, capture_id, modules):
        _, self._layout = _manifest(manifest)
        if not _identifier(capture_id):
            raise ValueError("invalid capture identifier")
        if not isinstance(modules, Mapping) or set(modules) != set(self._layout):
            raise ValueError("module mapping mismatch")
        self._modules = dict(modules)
        self._manifest = json.loads(json.dumps(manifest))
        self._id = capture_id
        seen = set()
        for layer in self._manifest["layers"]:
            module = self._modules[layer["id"]]
            _check_module(module, layer["expert_bytes"], len(layer["expert_bytes"]))
            if id(module) in seen:
                raise ValueError("aliased packed modules")
            seen.add(id(module))
        self._events = []
        self._requests = 0
        self._active = self._failed = False

    def step(self, forward):
        if self._active or self._failed:
            raise RuntimeError("observer busy or invalidated")
        if not callable(forward):
            raise TypeError("forward must be callable")
        if self._requests + sum(k for k, _ in self._layout.values()) > MAX_TRACE:
            raise ValueError("capture request limit reached")
        self._active = True
        handles, events = [], []
        layers = list(self._layout)
        token = len(self._events) // len(layers)

        def make_hook(layer):
            def hook(module, args, kwargs):
                if module.training or len(events) >= len(layers) or layers[len(events)] != layer:
                    raise ValueError("unexpected packed invocation")
                names = ("hidden_states", "top_k_index", "top_k_weights")
                if len(args) > 3 or set(kwargs) - set(names[len(args):]):
                    raise ValueError("unsupported expert call signature")
                values = dict(zip(names, args))
                values.update(kwargs)
                if set(values) != set(names):
                    raise ValueError("missing packed expert inputs")
                hidden, indices, weights = (values[n] for n in names)
                k, count = self._layout[layer]
                if (not all(isinstance(t, torch.Tensor) for t in (hidden, indices, weights))
                        or hidden.ndim != 2 or hidden.shape[0] != 1
                        or hidden.shape[1] != module.gate_up_proj.shape[2]
                        or tuple(indices.shape) != (1, k)
                        or tuple(weights.shape) != (1, k)
                        or indices.dtype not in (torch.int32, torch.int64)
                        or not weights.is_floating_point()):
                    raise ValueError("unsupported single-token packed selection")
                ids = indices.detach().cpu().tolist()[0]
                if len(set(ids)) != k or any(not 0 <= i < count for i in ids):
                    raise ValueError("invalid expert selection")
                # Canonical set order, explicitly NOT execution or router rank.
                events.append(dict(token=token, layer=layer, experts=sorted(ids)))
            return hook

        try:
            for layer in self._manifest["layers"]:
                module = self._modules[layer["id"]]
                _check_module(module, layer["expert_bytes"], len(layer["expert_bytes"]))
                handles.append(module.register_forward_pre_hook(
                    make_hook(layer["id"]), with_kwargs=True))
            with torch.no_grad():
                output = forward()
            if len(events) != len(layers):
                raise ValueError("missing packed expert invocation")
            self._events.extend(events)
            self._requests += sum(len(e["experts"]) for e in events)
            return output
        except BaseException:
            self._failed = True
            raise
        finally:
            for handle in reversed(handles):
                handle.remove()
            self._active = False

    def snapshot(self):
        if self._active or self._failed or not self._events:
            raise RuntimeError("no complete valid capture")
        return json.loads(json.dumps(dict(schema=SCHEMA, capture_id=self._id,
                                          manifest=self._manifest, events=self._events)))


def analyze(capture):
    """Order-independent same-layer reuse and logical selected-byte accounting."""
    if (not isinstance(capture, dict)
            or set(capture) != {"schema", "capture_id", "manifest", "events"}
            or capture["schema"] != SCHEMA or not _identifier(capture["capture_id"])):
        raise ValueError("invalid packed selection capture")
    sizes, layout = _manifest(capture["manifest"])
    events = capture["events"]
    if (not isinstance(events, list) or not 1 <= len(events) <= MAX_TRACE
            or len(events) % len(layout)):
        raise ValueError("incomplete or oversized capture")
    last = {}
    unique = set()
    requests = selected_bytes = repeated = repeated_bytes = eligible = 0
    for index, event in enumerate(events):
        names = _group(event, layout, index)  # validate only; not dispatch replay
        if event["experts"] != sorted(event["experts"]):
            raise ValueError("selection sets must use canonical order")
        current = set(names)
        layer = event["layer"]
        requests += len(names)
        if requests > MAX_TRACE:
            raise ValueError("capture request limit reached")
        unique.update(current)
        selected_bytes += sum(sizes[n] for n in current)
        if layer in last:
            eligible += len(current)
            overlap = current & last[layer]
            repeated += len(overlap)
            repeated_bytes += sum(sizes[n] for n in overlap)
        last[layer] = current
    return dict(schema="PHISTREAM_PACKED_SELECTION_ANALYSIS_V1",
                capture_sha256=_hash(capture), tokens=len(events)//len(layout),
                selected_expert_requests=requests,
                logical_selected_bytes=selected_bytes, unique_experts=len(unique),
                same_layer_previous_token_eligible=eligible,
                same_layer_previous_token_repeats=repeated,
                same_layer_previous_token_repeated_bytes=repeated_bytes,
                dispatch_order_observed=False, physical_io_measured=False,
                provenance="caller-declared-unverified", production_promoted=False)
