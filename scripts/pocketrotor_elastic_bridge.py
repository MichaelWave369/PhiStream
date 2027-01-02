"""R10 default-disconnected synthetic capability/admission contract.

No execution, clocks, resource queries, external imports or authority grants.
"""
import hashlib
import json
from itertools import islice

SCHEMA = "phistream.elastic-bridge.mock.v1"
CLASS = "SYNTHETIC_FIXTURE"
AUTHORITY = "NONE"
CAP = 1 << 50
TIME_MAX = (1 << 63) - 1
MIB = 1024 * 1024
MAX_AGE_MS = 300_000
# Upstream PhiElastic shadow floors; disk floor is this fixture's local rule.
FLOORS = {"ram": 4096 * MIB, "vram": 2048 * MIB, "disk": 1024 * MIB}
DEVICES = ("cpu", "cuda", "accelerator", "distributed")
TASKS = {"reflex": 2000, "routine": 8000, "analysis": 30000, "deep": 120000}
HEADER = ("schema", "classification", "authority")
CAP_FIELDS = HEADER + ("kind", "supported", "node_sha256", "epoch_sha256",
                       "device", "model_sha256", "backend_sha256", "context_limit",
                       "max_output_tokens", "resource_ids", "estimated_bytes")
REQ_FIELDS = HEADER + ("kind", "request_id", "room_id", "task_class", "risk",
                       "consent_ref", "capability_sha256", "policy_sha256",
                       "model_sha256", "backend_sha256", "device", "node_sha256",
                       "epoch_sha256", "input_sha256", "prompt_tokens",
                       "max_output_tokens", "created_ms", "deadline_ms")
POLICY_FIELDS = HEADER + ("kind", "policy_version", "device", "reserve_bytes",
                         "max_sample_age_ms")
SNAP_FIELDS = HEADER + ("kind", "snapshot_id_sha256", "node_sha256", "epoch_sha256",
                        "device", "observed_ms", "contended", "resources")
CONSENT_FIELDS = HEADER + ("kind", "reference", "subject", "request_sha256",
                           "issued_ms", "expires_ms", "decision")
RESOURCE_FIELDS = ("kind", "resource_sha256", "total_bytes", "free_bytes")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _bounded_items(value, count):
    # Never iterate cursor beyond the schema bound, even if the caller mutates
    # the original container while this snapshot is being taken.
    try:
        return tuple(islice(value.items(), count + 1))
    except (RuntimeError, KeyError) as exc:
        raise ValueError("object shape drift") from exc


def _dict(value, fields):
    count = len(fields)
    _require(type(value) is dict and len(value) == count, "object fields")
    items = _bounded_items(value, count)
    _require(len(items) == count and all(
        type(k) is str and len(k) <= 64 and k in fields for k, _ in items),
        "object fields")
    _require(len(value) == count, "object shape drift")
    checked = _bounded_items(value, count)
    _require(len(checked) == count and len(value) == count and all(
        type(k2) is str and k1 == k2 and v1 is v2
        for (k1, v1), (k2, v2) in zip(items, checked)), "object shape drift")
    # Copy only the verified fixed-size tuple, never the caller dictionary.
    return dict(items)


def _list_snapshot(value, cap):
    _require(type(value) is list and len(value) <= cap, "resource list bound")
    expected = len(value)
    _require(expected <= cap, "resource list drift")
    result = tuple(value[:cap + 1])
    _require(len(result) == expected and len(value) == expected, "resource list drift")
    return result


def _same_rows(raw, expected, cap):
    current = _list_snapshot(raw, cap)
    _require(len(current) == len(expected) and all(a is b for a, b in zip(current, expected)),
             "resource list drift")


def _int(value, low, high):
    _require(type(value) is int and low <= value <= high, "integer range")
    return value


def _bool(value):
    _require(type(value) is bool, "boolean required")
    return value


def _choice(value, options):
    _require(type(value) is str and len(value) <= 80 and value in options, "enum")
    return value


def _digest(value):
    _require(type(value) is str and len(value) == 64 and
             all(c in "0123456789abcdef" for c in value), "sha256")
    return value


def _id(value):
    _require(type(value) is str and 1 <= len(value) <= 80 and
             all(c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
                 for c in value), "identifier")
    return value


def _header(kind):
    return {"schema": SCHEMA, "classification": CLASS, "authority": AUTHORITY, "kind": kind}


def _check(raw, fields, kind):
    d = _dict(raw, fields)
    for key, expected in _header(kind).items():
        _require(type(d[key]) is str and len(d[key]) <= 80 and d[key] == expected,
                 "fixture schema or authority")
    return d


def _sha(value):
    # Only canonical bounded records built by validators are serialized.
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("ascii")).hexdigest()


def _resources(device):
    if device == "cpu":
        return ("ram", "disk")
    if device == "cuda":
        return ("ram", "disk", "vram")
    # Future device declarations are representable, not executable.
    return ()


def _bytes(value, names, minimum):
    d = _dict(value, names)
    return {name: _int(d[name], minimum, CAP) for name in names}


def _resource_ids(value, names):
    data = _dict(value, names)
    result = {name: _digest(data[name]) for name in names}
    _require(len(set(result.values())) == len(result), "resource identity alias")
    return result


def capability(raw):
    """PhiStream declared execution shape and conservative estimated demand."""
    d = _check(raw, CAP_FIELDS, "capability")
    dev = _choice(d["device"], DEVICES)
    support = _bool(d["supported"])
    _require(not support or dev in ("cpu", "cuda"), "unsupported capability declared supported")
    return {**_header("capability"), "supported": support, "device": dev,
            **{k: _digest(d[k]) for k in ("node_sha256", "epoch_sha256",
                                          "model_sha256", "backend_sha256")},
            "context_limit": _int(d["context_limit"], 2, 4096),
            "max_output_tokens": _int(d["max_output_tokens"], 1, 512),
            "resource_ids": _resource_ids(d["resource_ids"], _resources(dev)),
            "estimated_bytes": _bytes(d["estimated_bytes"], _resources(dev), 1)}


def policy(raw):
    """PhiElastic-like shadow reserve declaration, not a trust policy."""
    d = _check(raw, POLICY_FIELDS, "policy")
    dev = _choice(d["device"], DEVICES)
    version = _choice(d["policy_version"], ("elastic-shadow-v1",))
    return {**_header("policy"), "policy_version": version, "device": dev,
            "reserve_bytes": _bytes(d["reserve_bytes"], _resources(dev), 0),
            "max_sample_age_ms": _int(d["max_sample_age_ms"], 1, MAX_AGE_MS)}


def request(raw):
    """The caller's explicit requested scope; no external trust authority."""
    d = _check(raw, REQ_FIELDS, "request")
    created = _int(d["created_ms"], 0, TIME_MAX)
    deadline = _int(d["deadline_ms"], 1, 120000)
    _require(created <= TIME_MAX - deadline, "deadline overflow")
    return {**_header("request"), "request_id": _id(d["request_id"]),
            "room_id": _choice(d["room_id"], ("lab",)),
            "consent_ref": _id(d["consent_ref"]),
            "task_class": _choice(d["task_class"], TASKS),
            "risk": _choice(d["risk"], ("low", "review", "restricted")),
            "device": _choice(d["device"], DEVICES),
            **{k: _digest(d[k]) for k in ("capability_sha256", "policy_sha256",
                                          "model_sha256", "backend_sha256", "node_sha256",
                                          "epoch_sha256", "input_sha256")},
            "prompt_tokens": _int(d["prompt_tokens"], 1, 4096),
            "max_output_tokens": _int(d["max_output_tokens"], 1, 512),
            "created_ms": created, "deadline_ms": deadline}


def capability_sha256(raw):
    return _sha(capability(raw))


def policy_sha256(raw):
    return _sha(policy(raw))


def request_sha256(raw):
    return _sha(request(raw))


def _snapshot(raw):
    d = _check(raw, SNAP_FIELDS, "snapshot")
    dev = _choice(d["device"], DEVICES)
    captured = _list_snapshot(d["resources"], 6)
    rows = []
    for item in captured:
        r = _dict(item, RESOURCE_FIELDS)
        rows.append({"kind": _choice(r["kind"], FLOORS),
                     "resource_sha256": _digest(r["resource_sha256"]),
                     **{k: None if r[k] is None else _int(r[k], 0, CAP)
                        for k in ("total_bytes", "free_bytes")}})
    _same_rows(d["resources"], captured, 6)
    return {**_header("snapshot"), "snapshot_id_sha256": _digest(d["snapshot_id_sha256"]),
            "node_sha256": _digest(d["node_sha256"]),
            "epoch_sha256": _digest(d["epoch_sha256"]), "device": dev,
            "observed_ms": _int(d["observed_ms"], 0, TIME_MAX),
            "contended": _bool(d["contended"]), "resources": rows}


def _consent(raw):
    d = _check(raw, CONSENT_FIELDS, "consent")
    issued = _int(d["issued_ms"], 0, TIME_MAX)
    expires = _int(d["expires_ms"], 0, TIME_MAX)
    _require(issued < expires and expires - issued <= MAX_AGE_MS, "consent window")
    return {**_header("consent"), "reference": _id(d["reference"]),
            "subject": _choice(d["subject"], ("lab",)),
            "request_sha256": _digest(d["request_sha256"]),
            "issued_ms": issued, "expires_ms": expires,
            "decision": _choice(d["decision"], ("fixture_allow", "fixture_deny"))}


def _result(status, reason, *, evidence=None, resources=(), feasible=False):
    return {**_header("decision"), "status": status, "reason": reason,
            "evidence_sha256": evidence, "resources": list(resources),
            "synthetic_feasible": feasible, "execution_allowed": False,
            "production_authorized": False, "production_status": "HELD",
            "default_disconnected": True, "fallback_allowed": False,
            "lease_granted": False}


def _account(cap, pol, snap):
    expected = _resources(cap["device"])
    by_kind = {}
    identities = set()
    for r in snap["resources"]:
        kind, identity = r["kind"], r["resource_sha256"]
        if (kind not in expected or kind in by_kind or identity in identities
                or identity != cap["resource_ids"][kind]):
            return "HELD", "DUPLICATE_OR_WRONG_RESOURCE", [
                {**sample, "status": "HELD"} for sample in snap["resources"]]
        by_kind[kind] = r
        identities.add(identity)
    # Contradictions dominate missing values, permanent and transient capacity.
    for r in by_kind.values():
        total, free = r["total_bytes"], r["free_bytes"]
        if total == 0 or (total is not None and free is not None and free > total):
            return "HELD", "CONTRADICTORY_RESOURCE_COUNTERS", [
                {**sample, "status": "HELD"} for sample in snap["resources"]]
    rows = []
    for kind in expected:
        r = by_kind.get(kind)
        total = None if r is None else r["total_bytes"]
        free = None if r is None else r["free_bytes"]
        reserve = max(FLOORS[kind], pol["reserve_bytes"][kind])
        needed = cap["estimated_bytes"][kind] + reserve
        rows.append({"kind": kind, "resource_sha256": None if r is None else r["resource_sha256"],
                     "total_bytes": total, "free_bytes": free,
                     "estimated_demand_bytes": cap["estimated_bytes"][kind],
                     "effective_reserve_bytes": reserve, "needed_bytes": needed,
                     "status": ("UNKNOWN" if total is None or free is None else
                                "REFUSED" if total < needed else
                                "DEFERRED" if free < needed else "FIXTURE_FITS")})
    if any(r["status"] == "UNKNOWN" for r in rows):
        return "UNKNOWN", "MISSING_RESOURCE_EVIDENCE", rows
    if any(r["status"] == "REFUSED" for r in rows):
        return "REFUSED", "TOTAL_CAPACITY_INSUFFICIENT", rows
    if snap["contended"] or any(r["status"] == "DEFERRED" for r in rows):
        return "DEFERRED", "CONTENDED_OR_FREE_CAPACITY_INSUFFICIENT", rows
    return "SHADOW_ONLY", "SYNTHETIC_FEASIBLE_NOT_AUTHORITY", rows


def admit_mock(capability_record, policy_record, request_record, snapshot_record,
               consent_record, *, now_ms, cancelled=False):
    """A pure advisory decision. Never grants consent, dispatch or a lease."""
    try:
        now = _int(now_ms, 0, TIME_MAX)
        stop = _bool(cancelled)
        cap = capability(capability_record)
        pol = policy(policy_record)
        req = request(request_record)
        _require(req["capability_sha256"] == _sha(cap) and
                 req["policy_sha256"] == _sha(pol), "request pins")
    except ValueError:
        return _result("HELD", "INVALID_FIXTURE_CONTRACT")
    if stop:
        return _result("REFUSED", "CANCELLED")
    if req["created_ms"] > now:
        return _result("HELD", "FUTURE_REQUEST")
    if now - req["created_ms"] >= min(req["deadline_ms"], TASKS[req["task_class"]]):
        return _result("REFUSED", "DEADLINE_EXPIRED")
    if not cap["supported"] or req["device"] != cap["device"]:
        return _result("UNSUPPORTED", "CAPABILITY_NOT_SUPPORTED")
    if pol["device"] != cap["device"] or any(req[k] != cap[k] for k in
            ("model_sha256", "backend_sha256", "node_sha256", "epoch_sha256")):
        return _result("HELD", "CAPABILITY_SCOPE_MISMATCH")
    if (req["prompt_tokens"] + req["max_output_tokens"] > cap["context_limit"]
            or req["max_output_tokens"] > cap["max_output_tokens"]):
        return _result("REFUSED", "TOKEN_BUDGET_EXCEEDED")
    if req["risk"] != "low":
        return _result("HELD", "HUMAN_REVIEW_REQUIRED")
    try:
        consent = _consent(consent_record)
        _require(consent["reference"] == req["consent_ref"]
                 and consent["subject"] == req["room_id"]
                 and consent["request_sha256"] == _sha(req)
                 and req["created_ms"] <= consent["issued_ms"] <= now < consent["expires_ms"],
                 "consent scope/time")
    except ValueError:
        return _result("HELD", "INVALID_OR_ABSENT_CONSENT_FIXTURE")
    if consent["decision"] != "fixture_allow":
        return _result("REFUSED", "CONSENT_FIXTURE_DENIED")
    if snapshot_record is None:
        return _result("UNKNOWN", "MISSING_SNAPSHOT")
    try:
        snap = _snapshot(snapshot_record)
    except ValueError:
        return _result("HELD", "INVALID_SNAPSHOT")
    if any(snap[k] != cap[k] for k in ("device", "node_sha256", "epoch_sha256")):
        return _result("HELD", "SNAPSHOT_SCOPE_MISMATCH")
    if not req["created_ms"] <= snap["observed_ms"] <= now:
        return _result("HELD", "SNAPSHOT_TIME_OUTSIDE_REQUEST")
    if now - snap["observed_ms"] > pol["max_sample_age_ms"]:
        return _result("HELD", "STALE_SNAPSHOT")
    status, reason, rows = _account(cap, pol, snap)
    payload = {"capability": cap, "policy": pol, "request": req,
               "snapshot": snap, "consent": consent, "now_ms": now, "cancelled": stop}
    return _result(status, reason, evidence=_sha(payload), resources=rows,
                   feasible=status == "SHADOW_ONLY")