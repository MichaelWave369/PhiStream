"""A fully enumerated, original synthetic next-token task; no imported corpus."""
import hashlib
import json
import numpy as np

VOCAB = ["BOS", "ADD", "SUB", "MIN", "MAX", *[str(i) for i in range(9)]]
FEATURES = ["position", "is_operator", "is_operand", "operand_value", "known_input"]
OPS = (lambda a,b:(a+b)%9, lambda a,b:(a-b)%9, min, max)

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def dataset(seed=369):
    rows = [(op, a, b) for op in range(4) for a in range(9) for b in range(9)]
    # Within each operation, hold back 16 distinct operand pairs.
    rng = np.random.default_rng(seed)
    train, holdout = [], []
    for op in range(4):
        ix = rng.permutation(81)
        for k, i in enumerate(ix):
            _, a, b = rows[op*81+int(i)]
            x = [0, op+1, a+5, b+5]
            y = OPS[op](a,b)
            (holdout if k < 16 else train).append({"x":x, "y":int(y)})
    return {"schema":"bounceforge.dataset.v1", "source":"original enumerated arithmetic fixtures",
            "seed":seed, "vocab":VOCAB, "target_vocab":list(range(9)), "train":train, "holdout":holdout}

def arrays(rows):
    return np.array([r["x"] for r in rows], dtype=np.int64), np.array([r["y"] for r in rows], dtype=np.int64)

def features(x):
    """ANC-inspired observable input fields only; no future output/label."""
    position = np.broadcast_to(np.arange(x.shape[1], dtype=np.float64)/3, x.shape)
    operator = (x>=1)&(x<=4)
    operand = x>=5
    value = np.where(operand, (x-5)/8, 0)
    return np.stack([position, operator, operand, value, np.ones_like(x)], axis=-1).astype(np.float64)
