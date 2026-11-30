"""E1 metadata-only replay of weight residency; no tensor or GPU access."""
from collections import Counter, OrderedDict, defaultdict
import argparse
import json
from pathlib import Path

SCHEMA = "PHISTREAM_POCKETROTOR_E1_TRACE_V1"
MAX_TRACE = 100_000
MAX_POCKETS = 4096


def validate(sizes, train, evaluate, budget):
    if type(budget) is not int or not 1 <= budget <= 64 * 1024**3:
        raise ValueError("invalid byte budget")
    if not isinstance(sizes, dict) or not 1 <= len(sizes) <= MAX_POCKETS:
        raise ValueError("invalid pocket inventory")
    for name, size in sizes.items():
        if (not isinstance(name, str) or len(name) > 128
                or len(name.split("/")) < 2
                or any(not p or not p.isascii() or not p.isalnum()
                       for p in name.split("/"))
                or type(size) is not int or not 1 <= size <= 64 * 1024**3):
            raise ValueError("invalid pocket address or size")
    for seq in (train, evaluate):
        if not isinstance(seq, list) or not 1 <= len(seq) <= MAX_TRACE:
            raise ValueError("invalid trace length")
        if any(not isinstance(p, str) or p not in sizes for p in seq):
            raise ValueError("unknown pocket in trace")


def replay(sizes, train, evaluate, budget):
    """Train a frozen transition predictor; evaluate identical held-out requests.

    Addresses are finite slash-separated paths. Mesh prediction backs off
    from an exact pocket transition to its parent bubble. No evaluation
    lookahead or adaptive learning, and no inference/routing changes.
    """
    validate(sizes, train, evaluate, budget)
    exact, parent = defaultdict(Counter), defaultdict(Counter)
    for a, b in zip(train, train[1:]):
        exact[a][b] += 1
        parent[a.rsplit("/", 1)[0]][b] += 1

    def predict(a, mesh):
        counts = exact.get(a)
        if mesh and (not counts or sum(counts.values()) < 2):
            counts = parent.get(a.rsplit("/", 1)[0])
        if not counts:
            return None
        target, count = min(counts.items(), key=lambda p: (-p[1], p[0]))
        if count >= 2 and 2 * count > sum(counts.values()):
            return target
        return None

    def run(policy):
        cache = OrderedDict()
        used = peak = hits = misses = demand = speculative = 0
        issued = useful = wasted = evictions = bypasses = 0

        def insert(name, prefetched):
            nonlocal used, peak, wasted, evictions
            size = sizes[name]
            while used + size > budget:
                old, pending = cache.popitem(last=False)
                used -= sizes[old]
                wasted += int(pending)
                evictions += 1
            cache[name] = prefetched
            used += size
            peak = max(peak, used)

        for a in evaluate:
            if a in cache:
                hits += 1
                useful += int(cache[a])
                cache[a] = False
                cache.move_to_end(a)
            else:
                misses += 1
                demand += sizes[a]
                if sizes[a] <= budget:
                    insert(a, False)
                else:
                    bypasses += 1
            if policy != "lru":
                b = predict(a, policy == "mesh")
                # Conservative prefetch: never evict a demanded weight to
                # speculate. Unused capacity is the only admission budget.
                if b is not None and b not in cache and sizes[b] <= budget - used:
                    speculative += sizes[b]
                    issued += 1
                    insert(b, True)
        pending = sum(cache.values())
        assert issued == useful + wasted + pending
        return dict(policy=policy, requests=len(evaluate), hits=hits,
                    misses=misses, demand_bytes=demand,
                    prefetch_bytes=speculative, total_transfer_bytes=demand+speculative,
                    prefetch_issued=issued, prefetch_useful=useful,
                    prefetch_evicted_unused=wasted, prefetch_pending=pending,
                    evictions=evictions, oversize_bypasses=bypasses,
                    resident_bytes=used, peak_resident_bytes=peak)

    return dict(schema=SCHEMA, budget_bytes=budget,
                training_requests=len(train), evaluation_requests=len(evaluate),
                model_execution=False, physical_io_measured=False,
                production_promoted=False,
                runs=[run(p) for p in ("lru", "exact", "mesh")])


def demo():
    sizes = {"0/a": 4, "0/b": 4, "0/c": 4, "1/x": 4}
    # The held-out sibling 0/c has no exact transitions in training.
    return dict(sizes=sizes, train=["0/a", "1/x", "0/b", "1/x"] * 3,
                evaluate=["0/c", "1/x", "0/c", "1/x"], budget=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, help="Explicit local metadata JSON; omit for demo")
    args = parser.parse_args()
    data = demo()
    if args.trace:
        with args.trace.open("rb") as f:
            raw = f.read(16 * 1024**2 + 1)
        if len(raw) > 16 * 1024**2:
            raise ValueError("trace file exceeds 16 MiB")
        data = json.loads(raw)
        if not isinstance(data, dict) or set(data) != {"sizes", "train", "evaluate", "budget"}:
            raise ValueError("invalid trace fields")
    print(json.dumps(replay(**data), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
