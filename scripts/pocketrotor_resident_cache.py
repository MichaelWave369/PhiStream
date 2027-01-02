"""PocketRotor Phase 08A: isolated recency-only CPU fixture tier cache."""
from __future__ import annotations

from pathlib import Path
import stat
import struct

from scripts.pocketrotor_routed_parity import (
    FIXTURE, MAX_FIXTURE_FILE, DTYPE_BYTES, freeze_plan, plan_sha256,
    _require, _sha, _integer, _vector_bytes, _vector_sha,
)

SCHEMA = "PHISTREAM_FIXTURE_EXPERT_CACHE_CONTRACT_V1"
RECEIPT = "PHISTREAM_FIXTURE_EXPERT_CACHE_RECEIPT_V1"
MAX_EVENTS = 4096
MAX_TIER = 16 * 1024**2


def freeze_cache_contract(*, checkpoint_sha256, oracle_sha256, hidden_width,
                          intermediate_width, expert_count, catalog, hot_budget,
                          warm_budget, scratch_budget, host_budget, device_budget,
                          max_matrix_bytes):
    """Freeze catalog metadata and independent caps; no source access."""
    _integer(expert_count, 32, "Expert count")
    _integer(hidden_width, 64, "Hidden width")
    _integer(intermediate_width, 64, "Intermediate width")
    _require(type(catalog) is list and len(catalog) == expert_count, "Complete catalog required")
    catalog_plan = freeze_plan(
        kind=FIXTURE, checkpoint_sha256=checkpoint_sha256, shard_sha256=checkpoint_sha256,
        oracle_sha256=oracle_sha256, hidden_width=hidden_width,
        intermediate_width=intermediate_width, expert_count=expert_count,
        selection=catalog, hidden=[0.]*hidden_width, coefficients=[0.]*expert_count,
        reference=[0.]*hidden_width, host_budget=host_budget, device_budget=device_budget,
        max_matrix_bytes=max_matrix_bytes)
    _require([row["expert_id"] for row in catalog_plan["selection"]] == list(range(expert_count)),
             "Catalog must contain every expert exactly once in axis-zero order")
    return {
        "schema": SCHEMA, "status": "SYNTHETIC_CPU_CACHE_CONTRACT_ONLY",
        "catalog_plan": catalog_plan,  # zero vectors are metadata placeholders, never executed
        "hot_budget": _integer(hot_budget, MAX_TIER, "Hot budget", minimum=0),
        "warm_budget": _integer(warm_budget, MAX_TIER, "Warm budget", minimum=0),
        "scratch_budget": _integer(scratch_budget, MAX_TIER, "Scratch budget"),
        "policy": "recency", "device": "cpu",
        "field_acceptance": "HELD_FIELD", "authority": "NONE",
        "gpu_placement_verified": False, "production_promoted": False,
    }


def _identity(path):
    _require(path.is_file() and not path.is_symlink(), "Expected ordinary synthetic shard")
    info = path.stat()
    _require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= MAX_FIXTURE_FILE,
             "Synthetic shard size bound")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _key(expert):
    # Same lexical tie-break names as Phase 05A replay, not compute order.
    return f"L0/E{expert}"


def _pair_bytes(pair):
    return sum(t.numel()*t.element_size() for t in pair)


def _clone_pair(pair):
    return tuple(t.clone() for t in pair)


class FixtureResidentCache:
    """Exclusive serial owner of independently allocated CPU tier copies.

    Hot and warm describe logical roles, not actual accelerator placement.
    Cold source is never writable. Any failed operation invalidates and
    logically releases both retained tiers; no silent continuation.
    """
    def __init__(self, path, contract, contract_sha256, *, approve_fixture=False,
                 device="cpu"):
        if approve_fixture is not True:
            raise PermissionError("Explicit synthetic cache fixture approval required")
        _require(device == "cpu" and type(contract) is dict
                 and _sha(contract_sha256) == plan_sha256(contract),
                 "CPU-only frozen cache contract required")
        p = contract["catalog_plan"]
        rebuilt = freeze_cache_contract(
            checkpoint_sha256=p["checkpoint_sha256_declared"],
            oracle_sha256=p["oracle_source_sha256_declared"], hidden_width=p["hidden_width"],
            intermediate_width=p["intermediate_width"], expert_count=p["expert_count"],
            catalog=p["selection"], hot_budget=contract["hot_budget"],
            warm_budget=contract["warm_budget"], scratch_budget=contract["scratch_budget"],
            host_budget=p["host_budget"], device_budget=p["device_budget"],
            max_matrix_bytes=p["max_matrix_bytes"])
        _require(plan_sha256(rebuilt) == contract_sha256, "Cache contract drift")
        self._contract = rebuilt
        self._digest = contract_sha256
        self._catalog_plan = rebuilt["catalog_plan"]
        p = self._catalog_plan
        self._catalog = {_key(row["expert_id"]): row for row in self._catalog_plan["selection"]}
        self._path = Path(path).absolute()
        self._identity = _identity(self._path)

        from phistream.pocketrotor_file_source import FilePocketSource, MatrixPocket
        self._source = FilePocketSource(self._path, max_matrix_bytes=p["max_matrix_bytes"])
        entries = self._source._file.entries
        _require(set(entries) == {"gate_up","down"}, "Synthetic shard layout mismatch")
        self._pockets = {}
        for key, row in self._catalog.items():
            pair = []
            for name in ("gate_up","down"):
                d = row[name]
                entry = entries[name]
                _require(entry.shape == (p["expert_count"], *d["shape"])
                         and entry.dtype == d["dtype"], "Packed source declaration drift")
                pocket = MatrixPocket(d["tensor"], tuple(d["shape"]), d["dtype"], d["sha256"], d["expert"])
                self._source._range(pocket)
                pair.append(pocket)
            self._pockets[key] = tuple(pair)
        _require(_identity(self._path) == self._identity, "Source changed while opening")
        self._sizes = {k: sum(a.shape[0]*a.shape[1]*4 for a in pair)
                       for k,pair in self._pockets.items()}
        self._raw = {k: sum(a.shape[0]*a.shape[1]*DTYPE_BYTES[a.dtype] for a in pair)
                     for k,pair in self._pockets.items()}
        self._hot, self._warm, self._last = {}, {}, {}
        self._events = 0
        self._invalidated = self._closed = self._busy = False

    def close(self):
        if self._busy:
            raise RuntimeError("Cache event active")
        self._hot.clear()
        self._warm.clear()
        self._last.clear()
        self._closed = True

    def stats(self):
        # Fresh metadata only. No tensor reference escapes.
        return {"events": self._events, "invalidated": self._invalidated,
                "closed": self._closed, "hot_experts": sorted(self._hot),
                "warm_experts": sorted(self._warm),
                "hot_bytes": sum(_pair_bytes(p) for p in self._hot.values()),
                "warm_bytes": sum(_pair_bytes(p) for p in self._warm.values()),
                "field_acceptance": "HELD_FIELD"}

    def _check_plan(self, plan, expected_sha256, hidden, coefficients, reference):
        _require(type(plan) is dict and plan.get("kind") == FIXTURE
                 and _sha(expected_sha256) == plan_sha256(plan), "Fixture plan digest drift")
        p = self._catalog_plan
        rebuilt = freeze_plan(
            kind=FIXTURE, checkpoint_sha256=p["checkpoint_sha256_declared"],
            shard_sha256=p["shard_sha256_declared"], oracle_sha256=p["oracle_source_sha256_declared"],
            hidden_width=p["hidden_width"], intermediate_width=p["intermediate_width"],
            expert_count=p["expert_count"], selection=plan["selection"],
            hidden=hidden, coefficients=coefficients, reference=reference,
            host_budget=p["host_budget"], device_budget=p["device_budget"],
            max_matrix_bytes=p["max_matrix_bytes"])
        _require(plan_sha256(rebuilt) == expected_sha256, "Event plan differs from cache contract or vectors")
        for rec in rebuilt["selection"]:
            _require(rec == self._catalog[_key(rec["expert_id"])], "Stale or changed expert descriptor")
        return rebuilt

    def _scratch_pair(self, key, tier, source_reads):
        if tier == "hot":
            return _clone_pair(self._hot[key])
        if tier == "warm":
            return _clone_pair(self._warm[key])
        result = []
        for pocket in self._pockets[key]:
            matrix = self._source.read_matrix(pocket)
            source_reads.append({"tensor": pocket.tensor, "expert": pocket.expert,
                                 "sha256": pocket.sha256_hex})
            result.append(matrix.clone())
        return tuple(result)

    def run(self, plan, expected_sha256, *, hidden, coefficients, reference,
            approve_fixture=False, device="cpu"):
        if approve_fixture is not True:
            raise PermissionError("Explicit event fixture approval required")
        _require(device == "cpu", "No GPU or fallback in CPU fixture cache")
        if self._busy or self._closed or self._invalidated:
            raise RuntimeError("Cache unavailable")
        self._busy = True
        try:
            return self._run(plan, expected_sha256, hidden, coefficients, reference)
        except BaseException:
            # No reusable result or partial cache after a failed read/copy/parity.
            self._hot.clear()
            self._warm.clear()
            self._last.clear()
            self._invalidated = True
            raise
        finally:
            self._busy = False

    def _run(self, plan, expected_sha256, hidden, coefficients, reference):
        _require(self._events < MAX_EVENTS and _identity(self._path) == self._identity,
                 "Stale source identity or event cap")
        _require(type(hidden) is list and type(coefficients) is list and type(reference) is list,
                 "Require explicit vector lists")
        hidden, coefficients, reference = list(hidden), list(coefficients), list(reference)
        plan = self._check_plan(plan, expected_sha256, hidden, coefficients, reference)
        ids = [row["expert_id"] for row in plan["selection"]]
        keys = [_key(i) for i in ids]
        group = set(keys)
        largest = max(a.shape[0]*a.shape[1]*4 for k in keys for a in self._pockets[k])
        largest_raw = max(a.shape[0]*a.shape[1]*DTYPE_BYTES[a.dtype]
                          for k in keys for a in self._pockets[k])
        selected_bytes = sum(self._sizes[k] for k in keys)
        # Scratch is separate from both retained tiers AND two stage pools.
        # Count all selected FP32 transaction copies plus conservative one-matrix
        # conversion/clone allowance. Logical estimate, not allocator bound.
        scratch_need = selected_bytes + largest_raw + 2*largest
        if scratch_need > self._contract["scratch_budget"]:
            raise MemoryError("Selected transaction scratch workspace cap")
        promoted = {k: ("hot" if k in self._hot else "warm" if k in self._warm else "cold")
                    for k in keys}
        cold = {k for k in keys if promoted[k] == "cold"}
        last = dict(self._last)
        last.update({k: self._events for k in keys})

        import torch
        from phistream.pocketrotor_tiers import _retain
        from phistream.pocketrotor_file_source import FilePocketSource
        from phistream.pocketrotor_expert import SelectedExpert, execute_selected

        rank = lambda name: (-last[name], name)
        hot_target, hot_bytes = _retain(set(self._hot) | group, self._sizes,
                                       self._contract["hot_budget"], rank)
        warm_target, warm_bytes = _retain(set(self._warm) | cold, self._sizes,
                                         self._contract["warm_budget"], rank)
        # Stage the event's selected pairs only, in original native order.
        reads = []
        scratch = {k: self._scratch_pair(k,promoted[k],reads) for k in keys}
        _require(sum(_pair_bytes(pair) for pair in scratch.values()) == selected_bytes,
                 "Actual scratch tensor bytes mismatch")
        expected_reads = [{"tensor": a.tensor, "expert": a.expert, "sha256": a.sha256_hex}
                          for k in keys if k in cold for a in self._pockets[k]]
        _require(reads == expected_reads, "Cold selected-only read mismatch")
        materialized = {pocket:tensor for k in keys
                        for pocket,tensor in zip(self._pockets[k],scratch[k])}
        base = self._source
        staged = []
        class TransactionSource(FilePocketSource):
            def __init__(self):
                self._file = base._file
                self.max_matrix_bytes = base.max_matrix_bytes
            def read_matrix(self, pocket):
                self._range(pocket)
                tensor = materialized[pocket]
                staged.append(pocket)
                return tensor.clone()
        selected = [SelectedExpert(i,*self._pockets[k]) for i,k in zip(ids,keys)]
        def vec(values,width):
            return torch.tensor(struct.unpack(f"<{width}f",_vector_bytes(values,width)),
                                dtype=torch.float32,device="cpu")
        result, receipt = execute_selected(
            TransactionSource(), selected, vec(hidden,plan["hidden_width"]),
            vec(coefficients,len(keys)), vec(reference,plan["hidden_width"]),
            host_budget=plan["host_budget"], device_budget=plan["device_budget"],
            device="cpu", approve_local_execution=True)
        _require(staged == [a for k in keys for a in self._pockets[k]]
                 and receipt["selected_expert_ids"] == ids
                 and receipt["submitted_logical_copy_bytes"] == selected_bytes,
                 "Staging order/byte mismatch")
        _require(_identity(self._path) == self._identity, "Source changed during event")
        # Drop evictions before adding new independent owned copies. Only commit
        # after all reads, checks, and output parity pass. Failure invalidates.
        retained_copy_bytes = 0
        evictions = {}
        for tier,store,target,expected in (
            ("hot",self._hot,hot_target,hot_bytes),("warm",self._warm,warm_target,warm_bytes)):
            evictions[tier] = len(set(store)-target)
            for k in set(store)-target:
                del store[k]
            for k in sorted(target-set(store)):
                store[k] = _clone_pair(scratch[k])
                retained_copy_bytes += _pair_bytes(store[k])
            _require(sum(_pair_bytes(pair) for pair in store.values()) == expected,
                     "Retained tier byte mismatch")
        _require(_identity(self._path) == self._identity, "Source changed during cache commit")
        self._last = last
        self._events += 1
        hot_hits = {k for k in keys if promoted[k]=="hot"}
        warm_hits = {k for k in keys if promoted[k]=="warm"}
        return result, {
            "schema": RECEIPT, "status": "SYNTHETIC_CPU_TIER_CACHE_ROUTED_PARITY",
            "contract_sha256": self._digest, "plan_sha256": expected_sha256,
            "output_fp32_sha256": _vector_sha(result.tolist(),plan["hidden_width"]),
            "selected_expert_ids": ids, "pre_event_tiers": [promoted[k] for k in keys],
            "hot_hits": len(hot_hits), "warm_hits": len(warm_hits), "cold_misses": len(cold),
            "logical_cold_to_host_fp32_bytes": sum(self._sizes[k] for k in cold),
            "logical_host_to_hot_fp32_bytes": sum(self._sizes[k] for k in cold|warm_hits),
            "actual_cold_source_payload_bytes": sum(self._raw[k] for k in cold),
            "actual_cold_slice_reads": reads,
            "actual_selected_scratch_clone_bytes": selected_bytes,
            "actual_cache_hit_scratch_clone_bytes": sum(self._sizes[k] for k in hot_hits|warm_hits),
            "actual_retention_clone_bytes": retained_copy_bytes,
            "actual_adapter_clone_bytes": selected_bytes,
            "actual_staging_logical_copy_bytes": receipt["submitted_logical_copy_bytes"],
            "scratch_retained_tensor_bytes": selected_bytes,
            "scratch_matrix_workspace_estimate_bytes": scratch_need,
            "evictions": evictions, "cache": self.stats(),
            "retained_copy_budget_only": True, "physical_io_measured": False,
            "gpu_placement_verified": False, "full_shard_hash_verified": False,
            "source_identity": "caller-declared-shard-hash-and-sampled-file-stat",
            "source_authentication_verified": False,
            "full_model_execution": False, "production_promoted": False,
            "field_acceptance": "HELD_FIELD", "authority": "NONE",
            "phase07a_receipt": receipt,
        }
