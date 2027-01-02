"""PocketRotor R09: pure mock comparison, never an engine invocation."""
import hashlib
import json
import random
from fractions import Fraction

SCHEMA = "phistream.pocketrotor.comparator.v2"
CLASS = "SYNTHETIC_MOCK_ONLY"
ENGINES = ("phistream", "ollama", "llama.cpp", "sparecore")
# A receipt can't claim measured hardware results through this schema.
MAX_NS = 3_600_000_000_000
MAX_COUNTER = 1 << 60
MAX_TOKENS = 4096
IDENTITY = ("revision", "artifact_sha256")
WEIGHT_FORMATS = ("safetensors", "gguf", "pytorch-state-dict", "mock-format", "UNKNOWN")
QUANTIZATIONS = ("fp32", "fp16", "bf16", "int8", "int4", "q8_0", "q4_0",
                 "q4_k_m", "mock-fp16", "mock-q4", "UNKNOWN")
COMMON = ("model_family", "checkpoint_revision", "weight_sha256", "weight_format",
          "quantization", "cache_preparation_sha256",
          "tokenizer_sha256", "template_sha256", "prompt_sha256",
          "reference_sha256", "settings_sha256", "hardware_sha256",
          "context_tokens", "input_tokens", "output_tokens", "thinking", "device")
METRICS = ("setup_ns", "wall_ns", "ttft_ns", "prefill_ns", "decode_ns", "decoded_after_first",
           "peak_ram_bytes", "peak_vram_bytes", "physical_read_bytes",
           "physical_write_bytes", "energy_microjoules")
TIMING_SCOPE = "PREPARED_REQUEST_TO_FINAL_RESPONSE_SETUP_SEPARATE"
TOP = ("schema", "classification", "authority", "nonce_sha256", "seed", "pairs",
       "warmups", "cache_status", "timing_scope", "engines", "thresholds", "slots")


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _dict(value, keys):
    _require(type(value) is dict and len(value) == len(keys), "object fields")
    _require(all(type(k) is str and len(k) <= 64 and k in keys for k in value),
             "object fields")
    return dict(value)


def _int(value, low, high):
    _require(type(value) is int and low <= value <= high, "integer range")
    return value


def _label(value):
    _require(type(value) is str and 1 <= len(value) <= 96 and
             all(32 <= ord(c) <= 126 for c in value), "bounded label")
    return value


def _digest(value, optional=False):
    if optional and value is None:
        return None
    _require(type(value) is str and len(value) == 64 and
             all(c in "0123456789abcdef" for c in value), "sha256")
    return value


def _choice(value, choices):
    _require(type(value) is str and len(value) <= 96 and value in choices, "choice")
    return value


def _hash(value):
    # Input here has already been reconstructed from bounded schema values.
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("ascii")).hexdigest()


def _engine(name, raw):
    data = _dict(raw, IDENTITY + COMMON)
    out = {k: _label(data[k]) for k in ("revision", "model_family",
                                        "checkpoint_revision")}
    out["quantization"] = (None if data["quantization"] is None else
                           _choice(data["quantization"], QUANTIZATIONS))
    if name == "sparecore":
        _require(out["revision"] == "v0.1.28", "SpareCore external candidate pin")
    for k in ("artifact_sha256", "tokenizer_sha256", "template_sha256",
              "prompt_sha256", "reference_sha256", "settings_sha256",
              "hardware_sha256"):
        out[k] = _digest(data[k])
    out["weight_sha256"] = _digest(data["weight_sha256"], optional=True)
    out["weight_format"] = _choice(data["weight_format"], WEIGHT_FORMATS)
    out["cache_preparation_sha256"] = _digest(data["cache_preparation_sha256"], optional=True)
    out["context_tokens"] = _int(data["context_tokens"], 1, MAX_TOKENS)
    out["input_tokens"] = _int(data["input_tokens"], 1, MAX_TOKENS)
    out["output_tokens"] = _int(data["output_tokens"], 1, 256)
    _require(out["input_tokens"] + out["output_tokens"] - 1 <= out["context_tokens"],
             "context budget")
    out["thinking"] = _choice(data["thinking"], ("off", "on"))
    out["device"] = _choice(data["device"], ("cpu", "cuda", "other"))
    return out


def _thresholds(raw):
    data = _dict(raw, ("median_gain_bps", "faster_fraction_bps"))
    return {"median_gain_bps": _int(data["median_gain_bps"], 0, 10000),
            "faster_fraction_bps": _int(data["faster_fraction_bps"], 0, 10000)}


def freeze_plan(*, nonce_sha256, seed, pairs, warmups, cache_status, engines, thresholds):
    """Freeze declarative mock experiment; the nonce distinguishes fresh plans."""
    _digest(nonce_sha256)
    _int(seed, 0, 2**32 - 1)
    _int(pairs, 4, 20)
    _require(pairs % 2 == 0, "even pairs")
    _int(warmups, 0, 2)
    _choice(cache_status, ("cold_logical", "warm_logical", "UNKNOWN"))
    _require(type(engines) is dict and len(engines) in (3, 4), "engine set")
    _require(all(type(k) is str and len(k) <= 16 and k in ENGINES for k in engines)
             and all(k in engines for k in ENGINES[:3]), "engine set")
    declarations = {k: _engine(k, engines[k]) for k in ENGINES if k in engines}
    if cache_status == "warm_logical":
        _require(all(e["cache_preparation_sha256"] is not None for e in declarations.values()),
                 "warm preparation recipe required")
    limits = _thresholds(thresholds)
    slots = []
    for comparison in ENGINES[1:]:
        if comparison not in declarations:
            continue
        names = ("phistream", comparison)
        rng = random.Random(seed)
        order = [0] * (pairs // 2) + [1] * (pairs // 2)
        rng.shuffle(order)
        # Unscored warmup(s) for each arm before its balanced pairs.
        for index in range(warmups):
            for name in names:
                slots.append({"comparison": comparison, "stage": "warmup",
                              "pair": index, "engine": name})
        for index, reverse in enumerate(order):
            for name in (names[::-1] if reverse else names):
                slots.append({"comparison": comparison, "stage": "trial",
                              "pair": index, "engine": name})
    return {"schema": SCHEMA, "classification": CLASS, "authority": "NONE",
            "nonce_sha256": nonce_sha256, "seed": seed, "pairs": pairs,
            "warmups": warmups, "cache_status": cache_status, "timing_scope": TIMING_SCOPE,
            "engines": declarations,
            "thresholds": limits, "slots": slots}


def _validated_plan(plan):
    p = _dict(plan, TOP)
    for k, expected in (("schema", SCHEMA), ("classification", CLASS), ("authority", "NONE"),
                        ("timing_scope", TIMING_SCOPE)):
        _require(type(p[k]) is str and p[k] == expected, "mock plan class")
    canonical = freeze_plan(**{k: p[k] for k in ("nonce_sha256", "seed", "pairs",
                            "warmups", "cache_status", "engines", "thresholds")})
    raw_slots = p["slots"]
    _require(type(raw_slots) is list and len(raw_slots) == len(canonical["slots"]),
             "schedule length")
    for raw, expected in zip(raw_slots, canonical["slots"]):
        d = _dict(raw, ("comparison", "stage", "pair", "engine"))
        _require(type(d["pair"]) is int and all(type(d[k]) is str and
                 len(d[k]) <= 16 for k in ("comparison", "stage", "engine"))
                 and d == expected, "schedule drift")
    return canonical


def plan_sha256(plan):
    return _hash(_validated_plan(plan))


def _metrics(raw, output_tokens):
    data = _dict(raw, METRICS)
    out = {k: None if data[k] is None else _int(
        data[k], 0 if k != "wall_ns" else 1,
        MAX_NS if k.endswith("_ns") else (output_tokens - 1 if k == "decoded_after_first"
                                         else MAX_COUNTER)) for k in METRICS}
    wall = out["wall_ns"]
    first = out["ttft_ns"]
    prefill = out["prefill_ns"]
    decode = out["decode_ns"]
    count = out["decoded_after_first"]
    if wall is not None:
        _require(all(n is None or n <= wall for n in (first, prefill, decode)), "timing interval")
    if first is not None and prefill is not None:
        _require(prefill <= first, "prefill exceeds TTFT")
    if all(n is not None for n in (wall, first, decode)):
        _require(first + decode <= wall, "timing overlap")
    if count is not None and decode is not None:
        _require((count == 0 and decode == 0) or (count > 0 and decode > 0),
                 "decode count/duration")
    return out


def _quality(raw, total):
    data = _dict(raw, ("greedy_match_count", "task_correct"))
    count = data["greedy_match_count"]
    correctness = data["task_correct"]
    _require(correctness is None or type(correctness) is bool, "task correctness")
    return {"greedy_match_count": None if count is None else _int(count, 0, total),
            "task_correct": correctness}


def _receipt(raw, plan, canonical_sha, seen):
    d = _dict(raw, ("schema", "classification", "authority", "plan_sha256", "slot",
                    "engine_sha256", "cache_status", "weight_format", "cache_preparation_sha256",
                    "fresh_engine", "status",
                    "metrics", "quality"))
    for k, v in (("schema", SCHEMA), ("classification", CLASS), ("authority", "NONE")):
        _require(type(d[k]) is str and d[k] == v, "mock receipt class")
    _require(_digest(d["plan_sha256"]) == canonical_sha, "stale plan")
    index = _int(d["slot"], 0, len(plan["slots"]) - 1)
    _require(index not in seen, "duplicate receipt")
    engine = plan["engines"][plan["slots"][index]["engine"]]
    _require(_digest(d["engine_sha256"]) == _hash(engine), "engine drift")
    _require(_choice(d["weight_format"], WEIGHT_FORMATS) == engine["weight_format"],
             "weight format drift")
    _require(_digest(d["cache_preparation_sha256"], optional=True) ==
             engine["cache_preparation_sha256"], "cache preparation drift")
    _require(_choice(d["cache_status"], ("cold_logical", "warm_logical", "UNKNOWN"))
             == plan["cache_status"], "cache status mismatch")
    _require(type(d["fresh_engine"]) is bool and d["fresh_engine"], "fresh engine contract")
    status = _choice(d["status"], ("OK", "FAILED", "UNAVAILABLE", "CANCELLED", "UNKNOWN"))
    metrics = _metrics(d["metrics"], engine["output_tokens"])
    quality = _quality(d["quality"], engine["output_tokens"])
    if status == "OK" and metrics["decoded_after_first"] is not None:
        _require(metrics["decoded_after_first"] == engine["output_tokens"] - 1,
                 "incomplete decode")
    return index, {"status": status, "metrics": metrics, "quality": quality}


def make_mock_receipt(plan, slot, *, status, metrics, quality):
    """Fixture adapter only: packages caller-provided simulated data, no I/O."""
    p = _validated_plan(plan)
    index = _int(slot, 0, len(p["slots"]) - 1)
    result = {"schema": SCHEMA, "classification": CLASS, "authority": "NONE",
              "plan_sha256": _hash(p), "slot": index, "engine_sha256":
              _hash(p["engines"][p["slots"][index]["engine"]]),
              "cache_status": p["cache_status"],
              "weight_format": p["engines"][p["slots"][index]["engine"]]["weight_format"],
              "cache_preparation_sha256": p["engines"][p["slots"][index]["engine"]]
                  ["cache_preparation_sha256"], "fresh_engine": True,
              "status": status, "metrics": metrics, "quality": quality}
    _, checked = _receipt(result, p, _hash(p), {})
    result.update(checked)
    return result


def _ratio(n, d):
    value = Fraction(n, d)
    return {"numerator": value.numerator, "denominator": value.denominator}


def _nearest_rank(values, percentile):
    if not values:
        return None
    return sorted(values)[(len(values) * percentile + 99) // 100 - 1]


def _summary(rows):
    metrics = {}
    for key in METRICS:
        available = [r["metrics"][key] for r in rows if r["status"] == "OK"
                     and r["metrics"][key] is not None]
        # No metric promotion when any scheduled successful trial is missing.
        complete = len(available) == len(rows) and bool(rows)
        metrics[key] = {"known_count": len(available), "expected_count": len(rows),
                        "status": "MOCK_COMPLETE" if complete else "UNKNOWN",
                        "p50": _nearest_rank(available, 50) if complete else None,
                        "p95": _nearest_rank(available, 95) if complete else None}
    rates = []
    for r in rows:
        m = r["metrics"]
        count, elapsed = m["decoded_after_first"], m["decode_ns"]
        if (r["status"] == "OK" and count is not None and elapsed is not None
                and count > 0 and elapsed > 0):
            rates.append(Fraction(count * 1_000_000_000, elapsed))
    complete_rates = bool(rows) and len(rates) == len(rows)
    metrics["decode_tokens_per_second"] = {
        "known_count": len(rates), "expected_count": len(rows),
        "status": "MOCK_COMPLETE" if complete_rates else "UNKNOWN",
        "p50": _ratio(_nearest_rank(rates, 50), 1) if complete_rates else None,
        "p95": _ratio(_nearest_rank(rates, 95), 1) if complete_rates else None}
    return metrics


def _equal_config(a, b):
    differences = [k for k in COMMON if k != "weight_sha256" and a[k] != b[k]]
    if a["weight_sha256"] is None or b["weight_sha256"] is None:
        weights = "UNKNOWN"
    elif a["weight_sha256"] == b["weight_sha256"]:
        weights = "DECLARED_BYTE_IDENTICAL"
    else:
        weights = "NON_EQUIVALENT"
    if "UNKNOWN" in (a["weight_format"], b["weight_format"]):
        formats = "UNKNOWN"
    elif a["weight_format"] == b["weight_format"]:
        formats = "DECLARED_MATCH"
    else:
        formats = "NON_EQUIVALENT"
    if a["cache_preparation_sha256"] is None or b["cache_preparation_sha256"] is None:
        preparation = "UNKNOWN"
    elif a["cache_preparation_sha256"] == b["cache_preparation_sha256"]:
        preparation = "DECLARED_MATCH"
    else:
        preparation = "NON_EQUIVALENT"
    if any(x is None or x == "UNKNOWN" for x in (a["quantization"], b["quantization"])):
        quantization = "UNKNOWN"
    elif a["quantization"] == b["quantization"]:
        quantization = "DECLARED_MATCH"
    else:
        quantization = "NON_EQUIVALENT"
    return differences, weights, formats, preparation, quantization


def evaluate(plan, receipts):
    """Validate mock evidence, retain every scheduled slot, separate comparability."""
    p = _validated_plan(plan)
    sha = _hash(p)
    _require(type(receipts) is list and len(receipts) <= len(p["slots"]), "receipt count")
    seen = {}
    for raw in receipts:
        index, row = _receipt(raw, p, sha, seen)
        seen[index] = row
    unknown = {"status": "UNKNOWN", "metrics": dict.fromkeys(METRICS),
               "quality": {"greedy_match_count": None, "task_correct": None}}
    records = [{"slot": i, **s, "received": i in seen, **(seen.get(i) or
                {"status": unknown["status"], "metrics": dict(unknown["metrics"]),
                 "quality": dict(unknown["quality"])})} for i, s in enumerate(p["slots"])]
    summaries = {}
    for comparison in ENGINES[1:]:
        if comparison not in p["engines"]:
            continue
        a, b = p["engines"]["phistream"], p["engines"][comparison]
        differences, weights, formats, preparation, quantization = _equal_config(a, b)
        rows = [r for r in records if r["comparison"] == comparison]
        trial = [r for r in rows if r["stage"] == "trial"]
        arms = {name: _summary([r for r in trial if r["engine"] == name])
                for name in ("phistream", comparison)}
        complete = all(r["received"] and r["status"] == "OK" for r in rows)
        parity = complete and all(r["quality"]["greedy_match_count"] ==
                                   p["engines"][r["engine"]]["output_tokens"]
                                   and r["quality"]["task_correct"] is True for r in rows)
        comparable = (not differences and weights == "DECLARED_BYTE_IDENTICAL"
                      and formats == "DECLARED_MATCH" and preparation == "DECLARED_MATCH"
                      and quantization == "DECLARED_MATCH"
                      and p["cache_status"] != "UNKNOWN")
        timing_known = all(r["metrics"][k] is not None for r in trial
                           for k in ("wall_ns", "ttft_ns", "prefill_ns", "decode_ns",
                                     "decoded_after_first"))
        disposition = ("MOCK_COMPARABLE" if comparable else "HOLD_CONFIG_OR_WEIGHT")
        if not complete:
            disposition = "HOLD_INCOMPLETE"
        elif not parity:
            disposition = "HOLD_QUALITY"
        elif not timing_known:
            disposition = "UNKNOWN_TIMING"
        paired = []
        if comparable and complete and parity and timing_known:
            for index in range(p["pairs"]):
                pair = {r["engine"]: r["metrics"]["wall_ns"] for r in trial if r["pair"] == index}
                paired.append(Fraction(pair[comparison] - pair["phistream"], pair[comparison]))
        score = None
        if paired:
            ordered = sorted(paired)
            middle = len(ordered) // 2
            gain = (ordered[middle - 1] + ordered[middle]) / 2
            faster = Fraction(sum(x > 0 for x in paired), len(paired))
            score = {"median_relative_phistream_wall_gain": _ratio(gain, 1),
                     "phistream_faster_fraction": _ratio(faster, 1),
                     "passes_frozen_mock_thresholds":
                         gain * 10000 >= p["thresholds"]["median_gain_bps"] and
                         faster * 10000 >= p["thresholds"]["faster_fraction_bps"]}
        summaries[comparison] = {"config_differences": differences, "weight_identity": weights,
                                 "weight_format_identity": formats,
                                 "cache_preparation_identity": preparation,
                                 "quantization_identity": quantization,
                                 "disposition": disposition, "arms": arms, "mock_score": score}
    return {"schema": SCHEMA, "classification": CLASS, "authority": "NONE",
            "field_status": "HELD_FIELD", "plan_sha256": sha, "records": records,
            "comparisons": summaries}