# ΦBounceForge369 — R001 Genesis (Model Forge research lane)

**Scope:** Independently initialized shared-recurrent weights, deterministic
synthetic next-token data, paired ANC-inspired feature comparison, and a
training event stream for a future loading/training construct. This is a
separate research lane, not a replacement for the existing QLoRA Model Forge
or `phi-neural-tiny` Transformer experiment. No changes to inference,
routing, model download, memory residency or authority.

## Local operation

Requires NumPy (already a PhiStream dependency). The independent
`phistream_bounceforge` package does not import Torch, use CUDA, contact
external services, or load pretrained weights. Install PhiStream normally
to obtain the console script; a checkout with NumPy can run the same
module directly even without Torch.

```powershell
python -m phistream_bounceforge preflight
python -m unittest discover -s tests -p test_bounceforge.py -v
python -m phistream_bounceforge train --output artifacts/bounceforge --approve --steps 1000
python -m phistream_bounceforge verify artifacts/bounceforge/run-REPLACE_WITH_PRINTED_ID
python -m phistream_bounceforge predict artifacts/bounceforge/run-REPLACE_WITH_PRINTED_ID ADD 2 3
```

`phi-bounce-forge` is the installed alias. Preflight is offline, read-only,
no training, no GPU probe, no weight loading, and does not grant authority.
Explicit `--approve` is required by the training CLI; the operator owns
resource selection and approval. Steps, hidden width, batch, repeat depth,
learning rate and logical recurrent work are capped, not hard RAM/time
limits. Each run creates a new unique directory; no resume support or
automatic overwrite. Store outputs under `artifacts/` (already gitignored)
or an operator-selected local drive; **do not commit generated weights**.
The example paths are relative to the checkout. On WaveLab use a D: workspace
if desired. No automatic installation or scheduled jobs.

## Original model and experiment

The task predicts one digit (0–8) from four tokens:
[BOS, operation, operand, operand]. Operators are addition/subtraction
mod 9, min, max. This original enumerated generator has 324 unique inputs;
260 train and 64 heldout, 16 heldout pairs per operation. No outside material.

The model learns a token embedding, shared tanh recurrent transition
(repeated twice per token by default), and output projection. Backpropagation
through time and Adam (global gradient clip 1.0) update all parameters.
The default model has 4,025 FP64 parameters. No Transformer or general LM
capability is claimed.

Baseline and ANC arms have identical parameter shapes, random initial
weights, minibatches, optimizer, steps and data. Token-only baseline masks
five extra input channels; the ANC arm receives deterministic input-only
position, operator role, operand role, normalized operand value and a known
input flag. These are not the nine conceptual ANC dimensions. Masked
parameters are inactive in the baseline; active capacity differs. No labels,
future tokens, hidden test answers, third-party model outputs or private data
enter those features. ANC provenance, confidence and authority remain
outside the learned numerical representation. This does not implement
or modify the actual ANC protocol or currency.

## R001 local evidence (before repository integration)

The original NumPy CPU experiment was executed with Python 3.12.16,
NumPy 2.3.5, three initialization seeds and a single fixed dataset split
(seed 369). 1,000 optimizer steps per arm per seed. Six final checkpoints
were created and locally replayed. These are declared local measurements,
not independent hardware attestations.

| Seed | Baseline holdout accuracy | ANC holdout accuracy |
|---|---:|---:|
| 369 | 28.125% | 31.250% |
| 370 | 39.0625% | 35.9375% |
| 371 | 31.250% | 37.500% |
| Mean | 32.8125% | 34.8958% |

Both arms reached 100% training accuracy. Mean heldout loss was 3.43949
baseline versus 3.49591 ANC. The small descriptive accuracy increase
does not establish an advantage; loss is slightly worse and overfitting
is substantial. The holdout was observed throughout training; it is a
validation set, not an untouched final test. The three seeds are not
independent data splits. No promotion or selection by these results.

[Exact measured summary](bounceforge/r001_comparison.json).
[Offline training observatory](bounceforge/observatory.html) embeds the
actual first run event stream and accepts a selected JSONL replay. Open
the HTML locally; GitHub source preview is not a live application.
Its JS logic was tested with a mocked DOM; actual browser rendering
was not verified. Replay is not live GPU telemetry. The summary and
embedded events are historical records; **no checkpoint binary is
committed** and the historical hashes cannot be verified from this
repository alone. Reproduce locally and verify fresh receipts.

## Receipts and guardrails

Each completed run stores the original generated dataset, config,
event JSONL, initialization and final NPZ weights per arm, a receipt
with hashes and environment, and source digests for new runs.
No optimizer state (resume unsupported). Verify binds dataset and
config to the generator, bounds file sizes and configuration, checks
hashes, archive names and NPY shape/dtype before loading with
allow_pickle=False, and recomputes holdout loss and accuracy.
This is consistency checking of trusted operator-local files, not
cryptographic authentication, sandboxing, or safe parsing of arbitrary
third-party archives. NumPy/math-platform differences may prevent exact
replay; do not silently pass a mismatch. Do not import foreign checkpoints.

The append-only-in-process event stream is intended for an operator-selected
read-only consumer. See [Relay handoff](bounceforge/RELAY_HANDOFF.md).
No runtime or Vessie interface is connected. No service, commands in
events, automatic launch, publishing, registered active model or release.

## Next research gates

- Repeat with preregistered fresh splits and a separate final test; compare
  active-parameter and computation matched controls.
- Assess whether input metadata improves meaningful generalization, not
  just memorization or engineering intuition.
- Use the existing `phi-neural-tiny` lane for a conventional Transformer
  comparative protocol. Develop CUDA parity and resource gating only in
  a separately approved milestone.
- Inspect Relay's actual loading construct and integrate only a read-only
  event consumer before any live process supervisor.
- Original audio or language training requires separately reviewed,
  provenance-verified data and architectures.

Ledger Above Ego. Research candidate; human-owned release.
