"""Order-independent hot/warm/cold residency replay for packed selections.

All movements are logical byte accounting; no tensors or device IO.
"""
from collections import Counter, deque
import argparse
import json
from pathlib import Path

from .pocketrotor_dispatch import _manifest, _group, _read
from .pocketrotor_packed import analyze

SCHEMA = "PHISTREAM_PACKED_TIER_REPLAY_V1"
MAX_BUDGET = 64 * 1024**3


def _budget(value):
    if type(value) is not int or not 0 <= value <= MAX_BUDGET:
        raise ValueError("tier budget must be an integer from 0 to 64 GiB")


def _retain(candidates, sizes, capacity, rank):
    """Select complete immutable pockets, using deterministic tie breaks."""
    kept, used = set(), 0
    for name in sorted(candidates, key=rank):
        size = sizes[name]
        if size <= capacity - used:
            kept.add(name)
            used += size
    return kept, used


def replay_tiers(capture, hot_bytes, warm_bytes, window=32):
    """Compare recency and rolling-frequency retention on identical sets.

    Each selected layer event is an unordered set. Charge hits from the
    pre-event state, then update retention using only current/past events.
    Hot and warm are independent read-only copies; overlap consumes both
    budgets. Cold is immutable backing. No speculative transfers.
    """
    _budget(hot_bytes)
    _budget(warm_bytes)
    if type(window) is not int or not 1 <= window <= 256:
        raise ValueError("window must be an integer from 1 to 256")
    evidence = analyze(capture)
    sizes, layout = _manifest(capture["manifest"])
    groups = [frozenset(_group(event, layout, i))
              for i, event in enumerate(capture["events"])]

    def run(policy):
        hot, warm = set(), set()
        history, frequency, last = deque(), Counter(), {}
        totals = dict(hot_hits=0, warm_hits=0, cold_misses=0,
                      hot_hit_bytes=0, warm_hit_bytes=0, cold_miss_bytes=0,
                      hot_evictions=0, warm_evictions=0,
                      peak_hot_bytes=0, peak_warm_bytes=0)
        for tick, group in enumerate(groups):
            hot_hits = group & hot
            warm_hits = (group - hot) & warm
            cold = group - hot - warm
            for key, names in (("hot_hits", hot_hits), ("warm_hits", warm_hits),
                               ("cold_misses", cold)):
                totals[key] += len(names)
            for key, names in (("hot_hit_bytes", hot_hits),
                               ("warm_hit_bytes", warm_hits),
                               ("cold_miss_bytes", cold)):
                totals[key] += sum(sizes[n] for n in names)

            # Simultaneous demand accounting precedes all admissions.
            history.append(group)
            frequency.update(group)
            if len(history) > window:
                for name in history.popleft():
                    frequency[name] -= 1
                    if not frequency[name]:
                        del frequency[name]
            for name in group:
                last[name] = tick

            def rank(name):
                if policy == "window-frequency":
                    return (-frequency[name], -last[name], name)
                return (-last[name], name)

            # A cold miss stages through host and device. Warm copies can
            # be retained from that staging; a hot-only hit never creates
            # a host copy. Eviction drops immutable copies, no writeback.
            new_hot, hot_used = _retain(hot | group, sizes, hot_bytes, rank)
            new_warm, warm_used = _retain(warm | cold, sizes, warm_bytes, rank)
            totals["hot_evictions"] += len(hot - new_hot)
            totals["warm_evictions"] += len(warm - new_warm)
            hot, warm = new_hot, new_warm
            totals["peak_hot_bytes"] = max(totals["peak_hot_bytes"], hot_used)
            totals["peak_warm_bytes"] = max(totals["peak_warm_bytes"], warm_used)

        totals["cold_to_host_bytes"] = totals["cold_miss_bytes"]
        totals["host_to_hot_bytes"] = totals["cold_miss_bytes"] + totals["warm_hit_bytes"]
        totals["total_logical_link_bytes"] = (totals["cold_to_host_bytes"]
                                               + totals["host_to_hot_bytes"])
        totals["final_hot_bytes"] = sum(sizes[n] for n in hot)
        totals["final_warm_bytes"] = sum(sizes[n] for n in warm)
        return dict(policy=policy, **totals)

    return dict(schema=SCHEMA, capture_sha256=evidence["capture_sha256"],
                hot_budget_bytes=hot_bytes, warm_budget_bytes=warm_bytes,
                history_window_events=window, selected_requests=evidence["selected_expert_requests"],
                selected_bytes=evidence["logical_selected_bytes"],
                capture_provenance="caller-declared-unverified",
                physical_io_measured=False, dispatch_order_observed=False,
                model_execution=False, production_promoted=False,
                runs=[run("recency"), run("window-frequency")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--hot-bytes", type=int, required=True)
    parser.add_argument("--warm-bytes", type=int, required=True)
    parser.add_argument("--window", type=int, default=32)
    args = parser.parse_args()
    result = replay_tiers(_read(args.capture), args.hot_bytes, args.warm_bytes,
                          args.window)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
