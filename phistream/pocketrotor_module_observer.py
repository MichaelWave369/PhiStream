"""Opt-in observer of real eager expert-module invocations, not fused routing.

Requires a caller-owned model and explicit single-token forward calls.
"""
from __future__ import annotations

from collections.abc import Mapping
import torch

from .pocketrotor_dispatch import DispatchCapture, _manifest


class ExpertModuleObserver:
    """Observe one token at a time; return the original forward result.

    The explicit module mapping is an operator assertion, not automatic backend
    authentication. Only ordinary eager experts with one rank-2, one-row
    positional tensor input are supported. No model loading or weight movement.
    """

    def __init__(self, manifest, capture_id, expert_modules):
        _, layout = _manifest(manifest)
        if not isinstance(expert_modules, Mapping) or set(expert_modules) != set(layout):
            raise ValueError("module mapping must match selected manifest layers")
        self._modules = {}
        seen = set()
        for layer, (_, count) in layout.items():
            modules = expert_modules[layer]
            if not isinstance(modules, (list, tuple)) or len(modules) != count:
                raise ValueError("module inventory does not match expert count")
            for module in modules:
                if not isinstance(module, torch.nn.Module) or module.training:
                    raise ValueError("experts must be eager torch modules in eval mode")
                # Reject aliases and nested expert modules sharing children.
                children = {id(child) for child in module.modules()}
                if seen & children:
                    raise ValueError("shared or nested expert modules are unsupported")
                seen.update(children)
            self._modules[layer] = tuple(modules)
        self._capture = DispatchCapture(manifest, capture_id)
        self._layout = layout
        self._token = 0
        self._active = False
        self._failed = False

    def step(self, forward):
        """Call the supplied zero-argument single-token forward exactly once.

        Hooks exist only during this call. A failed or invalid step invalidates
        the capture rather than silently dropping events. Caller must ensure
        exclusive, serial execution; this observer is not thread-safe.
        """
        if self._active or self._failed:
            raise RuntimeError("observer is busy or invalidated")
        if not callable(forward):
            raise TypeError("forward must be callable")
        self._active = True
        handles = []
        events = []
        max_events = sum(k for k, _ in self._layout.values())

        def make_hook(layer, expert):
            def hook(module, args):
                if (module.training or len(args) != 1
                        or not isinstance(args[0], torch.Tensor)
                        or args[0].ndim != 2 or args[0].shape[0] != 1):
                    raise ValueError("expected one eager single-row expert input")
                if len(events) >= max_events:
                    raise ValueError("too many expert invocations in one token")
                events.append((layer, expert))
                # Returning None leaves the module inputs unchanged.
            return hook

        try:
            for layer, modules in self._modules.items():
                for expert, module in enumerate(modules):
                    handles.append(module.register_forward_pre_hook(make_hook(layer, expert)))
            with torch.no_grad():
                output = forward()
            offset = 0
            groups = []
            for layer, (k, _) in self._layout.items():
                group = events[offset:offset + k]
                if len(group) != k or any(item[0] != layer for item in group):
                    raise ValueError("missing or out-of-order expert invocation")
                experts = [item[1] for item in group]
                if len(set(experts)) != k:
                    raise ValueError("duplicate expert invocation")
                groups.append((layer, experts))
                offset += k
            if offset != len(events):
                raise ValueError("unexpected expert invocation")
            for layer, experts in groups:
                self._capture.observe(self._token, layer, experts)
            self._token += 1
            return output
        except BaseException:
            self._failed = True
            raise
        finally:
            for handle in reversed(handles):
                handle.remove()
            self._active = False

    def snapshot(self):
        if self._active or self._failed:
            raise RuntimeError("cannot export busy or invalidated observer")
        return self._capture.snapshot()
