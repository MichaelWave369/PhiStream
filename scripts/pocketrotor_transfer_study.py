"""PocketRotor Phase 08B: frozen offline comparisons and separate E2 shadow."""
from __future__ import annotations

import random

from scripts.pocketrotor_routed_parity import _integer, _require, _sha, plan_sha256
from scripts.pocketrotor_e2 import SCHEMA as E2_SCHEMA, analyze as e2_analyze

PLAN = "PHISTREAM_TRANSFER_STUDY_PLAN_V1"
REPORT = "PHISTREAM_TRANSFER_STUDY_REPORT_V1"
HOLDOUTS = ("same_family", "shifted")
PAIRS = (("sequential", "recency"), ("sequential", "window-frequency"),
         ("recency", "window-frequency"))
METRICS = ("ttft_seconds", "prefill_seconds", "decode_tokens_per_second",
           "end_to_end_wall_seconds", "p50_seconds", "p95_seconds",
           "peak_ram_bytes", "peak_vram_bytes", "physical_disk_read_bytes",
           "actual_host_device_copy_timeline", "actual_compute_timeline",
           "energy_joules", "native_reference_parity")
MAX_EVENTS = 2048


def field_protocol(*, pairs, seed, warmups):
    """Balanced AB/BA field plan only. Never executes a trial."""
    _integer(pairs, 20, "Pair count", minimum=4)
    _require(pairs % 2 == 0, "Require even AB/BA pair count")
    _integer(seed, 2**32-1, "Seed", minimum=0)
    _integer(warmups, 2, "Unscored warmups", minimum=0)
    rng = random.Random(seed)
    schedule = []
    for holdout in HOLDOUTS:
        for phase in ("cold-logical", "warm-logical"):
            for a,b in PAIRS:
                order = [(a,b)]*(pairs//2)+[(b,a)]*(pairs//2)
                rng.shuffle(order)
                schedule.append({"holdout": holdout, "phase": phase,
                                 "comparison": [a,b], "pairs": [list(p) for p in order]})
    return {
        "status":"HELD_FIELD", "seed":seed, "pairs_per_comparison":pairs,
        "unscored_warmups_per_arm":warmups, "schedule":schedule,
        "setup":"fresh independent engine/cache for cold, same-arm retained cache only for warm",
        "timing":"separate prefill/TTFT/decode and end-to-end; actual completion timeline, not pending events",
        "controls":"same immutable weights, reference, ordered workload, settings, device and explicit budgets",
        "acceptance":"full reference parity every warmup/trial; further review only",
        "minimum_median_paired_wall_gain_fraction":.05,
        "minimum_faster_pair_fraction":.75,
        "metrics_required":list(METRICS), "physical_results":{k:None for k in METRICS},
        "cache_temperature_scope":"logical only; OS/disk cache requires independent evidence",
        "failed_trials_retained":True, "unmeasured_status":"UNKNOWN",
        "authority":"NONE", "production_promoted":False,
    }


def _sequence(capture):
    return [(e["layer"],tuple(e["experts"])) for e in capture["events"]]


def _contains(longer, shorter):
    # Exact contiguous route overlap, not proof of shared token/text identity.
    if not shorter:
        return False
    prefix = [0]*len(shorter)
    j = 0
    for i in range(1,len(shorter)):
        while j and shorter[i] != shorter[j]:
            j = prefix[j-1]
        if shorter[i] == shorter[j]:
            j += 1
        prefix[i] = j
    j = 0
    for item in longer:
        while j and item != shorter[j]:
            j = prefix[j-1]
        if item == shorter[j]:
            j += 1
            if j == len(shorter):
                return True
    return False


def _distinct(a,b):
    left,right = _sequence(a),_sequence(b)
    _require(a["capture_id"] != b["capture_id"]
             and not _contains(left,right) and not _contains(right,left),
             "HOLD: reused capture ID or exact contiguous route sequence")


def _bounded(capture):
    _require(type(capture) is dict and type(capture.get("events")) is list
             and 1 <= len(capture["events"]) <= MAX_EVENTS, "Study event bound")
    manifest = capture.get("manifest")
    _require(type(manifest) is dict and type(manifest.get("layers")) is list
             and 1 <= len(manifest["layers"]) <= 16, "Study layer bound")
    for layer in manifest["layers"]:
        _require(type(layer) is dict and type(layer.get("expert_bytes")) is list
                 and 1 <= len(layer["expert_bytes"]) <= 256
                 and type(layer.get("top_k")) is int and 1 <= layer["top_k"] <= 8,
                 "Study expert/group bound")
    from phistream.pocketrotor_packed import analyze
    return analyze(capture)


def freeze_study(calibration, holdouts, *, hot_bytes, warm_bytes,
                 reference_sha256, pairs=4, seed=369, warmups=1):
    """Preregister exact route captures, reference declaration and policy."""
    from phistream.pocketrotor_policy_study import calibrate
    _sha(reference_sha256)
    protocol = field_protocol(pairs=pairs,seed=seed,warmups=warmups)
    _bounded(calibration)
    # Window selection occurs before looking at either holdout.
    policy = calibrate(calibration,hot_bytes,warm_bytes)
    _require(type(holdouts) is dict and set(holdouts) == set(HOLDOUTS),
             "Require both frozen same-family and shifted holdout captures")
    for name in HOLDOUTS:
        held = holdouts[name]
        _bounded(held)
        _require(plan_sha256(held["manifest"]) == policy["manifest_sha256"],
                 "Holdout manifest differs from calibration")
        _distinct(calibration,held)
    _distinct(holdouts[HOLDOUTS[0]],holdouts[HOLDOUTS[1]])
    return {
        "schema":PLAN, "status":"FROZEN_LOGICAL_STUDY_NOT_EXECUTED",
        "calibration_sha256":plan_sha256(calibration),
        "holdout_sha256":{name:plan_sha256(holdouts[name]) for name in HOLDOUTS},
        "reference_sha256_declared":reference_sha256,
        "policy_plan":policy, "field_protocol":protocol,
        "capacity_ceiling":{"hot_bytes":hot_bytes,"warm_bytes":warm_bytes},
        "sequential_retention":{"hot_bytes":0,"warm_bytes":0},
        "prediction_shadow":"E2 single-cache logical only, separately scored",
        "calibration_time_independently_verified":False,
        "capture_authentication_verified":False,"reference_parity_verified":False,
        "field_acceptance":"HELD_FIELD","authority":"NONE","production_promoted":False,
    }


def shadow_replay(*, expert_count, expert_bytes, top_k, hot_bytes, train, held,
                  cancelled=False):
    """Optional E2 single-cache shadow; no prefetch dispatch or tier promotion."""
    _require(type(cancelled) is bool, "Cancellation must be boolean")
    if cancelled:
        return {"status":"HELD_CANCELLED_NO_SHADOW_REPLAY","physical_dispatch":False}
    # E2's supported shape and budget are narrower than the two-tier study.
    if (type(expert_count) is not int or not 4 <= expert_count <= 256
            or type(expert_bytes) is not int or not 1 <= expert_bytes <= 16*1024**2
            or type(top_k) is not int or not 1 <= top_k <= min(8,expert_count)
            or type(hot_bytes) is not int or not top_k*expert_bytes <= hot_bytes <= 2*1024**3
            or not isinstance(train,list) or not 2 <= len(train) <= MAX_EVENTS
            or not isinstance(held,list) or not 2 <= len(held) <= MAX_EVENTS):
        return {"status":"HELD_UNSUPPORTED_SHADOW_SHAPE_OR_BUDGET","physical_dispatch":False}
    _require(all(type(row) is list and len(row)==top_k for row in train+held),
             "Shadow group shape drift")
    if _contains(train,held) or _contains(held,train):
        return {"status":"HELD_REUSED_SHADOW_SEQUENCE","physical_dispatch":False}
    trace = {"schema":E2_SCHEMA,"expert_count":expert_count,"expert_bytes":expert_bytes,
             "capacity_bytes":hot_bytes,"max_prefetch":1,
             "train":train,"holdouts":{"held":held}}
    result = e2_analyze(trace)
    outcome = result["holdouts"]["held"]
    for arm in outcome["results"].values():
        _require(arm["total_transfer_bytes"] == arm["demand_bytes"]+arm["prefetch_bytes"]
                 and arm["prefetch_loads"] == arm["useful_prefetch"] +
                 arm["wasted_prefetch_evictions"] + arm["unused_prefetch_at_end"]
                 and arm["peak_resident_bytes"] <= hot_bytes,
                 "Shadow accounting mismatch")
    return {"status":"LOGICAL_SHADOW_ONLY","trace_sha256":result["source_trace_sha256"],
            "training_sha256":result["training_sha256"],"capacity_bytes":hot_bytes,
            "warm_tier_included":False,"physical_dispatch":False,
            "comparable_to_two_tier_arms":False,"outcome":outcome,
            "production_promoted":False}


def evaluate_study(plan, expected_sha256, calibration, holdouts, *, cancelled=False):
    """Replay only frozen inputs. Preserve all negative outcomes; no I/O."""
    _require(type(cancelled) is bool,"Cancellation must be boolean")
    if cancelled:
        return {"schema":REPORT,"status":"HELD_CANCELLED_NO_REPLAY","authority":"NONE",
                "model_execution":False,"physical_dispatch":False,"field_acceptance":"HELD_FIELD"}
    _require(type(plan) is dict and _sha(expected_sha256)==plan_sha256(plan),
             "Frozen study digest drift")
    policy=plan["policy_plan"]
    protocol=plan["field_protocol"]
    rebuilt=freeze_study(calibration,holdouts,hot_bytes=policy["hot_bytes"],
                         warm_bytes=policy["warm_bytes"],reference_sha256=plan["reference_sha256_declared"],
                         pairs=protocol["pairs_per_comparison"],seed=protocol["seed"],
                         warmups=protocol["unscored_warmups_per_arm"])
    _require(plan_sha256(rebuilt)==expected_sha256,"Frozen study inputs or policy changed")
    from phistream.pocketrotor_policy_study import evaluate
    from phistream.pocketrotor_tiers import replay_tiers
    results={}
    for name in HOLDOUTS:
        held=holdouts[name]
        scored=evaluate(policy,calibration,held)
        seq=replay_tiers(held,0,0,policy["selected_window"])["runs"][0]
        seq=dict(seq,policy="sequential-zero-retention")
        rec,freq=scored["replay"]["runs"]
        arms={"sequential":seq,"recency":rec,"window-frequency":freq}
        for arm_name,arm in arms.items():
            _require(arm["hot_hit_bytes"]+arm["warm_hit_bytes"]+arm["cold_miss_bytes"]
                     == scored["replay"]["selected_bytes"]
                     and arm["total_logical_link_bytes"]==arm["cold_to_host_bytes"]+arm["host_to_hot_bytes"],
                     "Logical tier accounting mismatch")
            # Independent copy budgets double-charge overlap by construction.
            arm["final_independent_combined_bytes"]=arm["final_hot_bytes"]+arm["final_warm_bytes"]
            arm["upper_bound_sum_of_tier_peaks_bytes"]=arm["peak_hot_bytes"]+arm["peak_warm_bytes"]
            arm["prefetch_bytes"]=0  # no speculation in two-tier arms
            arm["capacity_ceiling"]=dict(rebuilt["capacity_ceiling"])
            arm["retention_is_deliberately_zero"]=arm_name=="sequential"
        shadow={}
        for layer in held["manifest"]["layers"]:
            sizes=layer["expert_bytes"]
            if len(set(sizes))!=1:
                shadow[str(layer["id"])]={"status":"HELD_NONUNIFORM_SHADOW_EXPERT_BYTES",
                                          "physical_dispatch":False}
                continue
            def stream(c): return [e["experts"] for e in c["events"] if e["layer"]==layer["id"]]
            shadow[str(layer["id"])]=shadow_replay(
                expert_count=len(sizes),expert_bytes=sizes[0],top_k=layer["top_k"],
                hot_bytes=policy["hot_bytes"],train=stream(calibration),held=stream(held))
        results[name]={"holdout_sha256":rebuilt["holdout_sha256"][name],
                       "arms":arms,"frequency_outcome":scored["outcome"],
                       "recency_minus_frequency_bytes":scored["baseline_minus_candidate_bytes"],
                       "shadow":shadow,"cache_initial_state":"cold-logical"}
    return {"schema":REPORT,"status":"LOGICAL_STUDY_REPLAY_ONLY",
            "plan_sha256":expected_sha256,"holdouts":results,
            "frozen_history_window":policy["selected_window"],
            "physical_metric_status":"UNKNOWN","physical_metrics":{k:None for k in METRICS},
            "warm_logical_execution_performed":False,"reference_parity_verified":False,
            "physical_io_measured":False,"physical_dispatch":False,"model_execution":False,
            "field_acceptance":"HELD_FIELD","authority":"NONE","production_promoted":False}
