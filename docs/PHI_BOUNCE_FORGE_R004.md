# ΦBounceForge369 R004 — native PyTorch CPU backend candidate

R001–R003 merged. R004 adds explicit native PyTorch CPU FP64 forward
propagation, automatic differentiation and Adam to the existing
independently initialized recurrent learning lane. NumPy is unchanged as
the default engine and the analytical reference. No QLoRA, tiny Transformer,
inference, Vessie/Infinite Home desktop or ANC protocol changes.

## Run the gate before WaveLab training

From a PhiStream checkout using an already installed compatible PyTorch
and NumPy environment:

```powershell
python -m phistream_bounceforge preflight --backend torch-cpu
python -m phistream_bounceforge torch-parity --approve
python -m phistream_bounceforge train --backend torch-cpu --output artifacts/bounceforge --approve --steps 100 --every 20
python -m phistream_bounceforge verify artifacts/bounceforge/run-REPLACE_WITH_PRINTED_ID
python -m phistream_bounceforge.event_bridge artifacts/bounceforge/run-REPLACE_WITH_PRINTED_ID
```

Preflight reports import discoverability, not successful import or readiness;
no training, Torch import or explicit GPU probe. If Torch is unavailable
or parity fails, stop and review. No fallback, installation, download,
external material or auto-device selection. Both approved parity and
training invoke bounded synthetic CPU optimizer updates; training invokes
the gate again before creating the run. For small CPU matrices, an operator
may choose a low thread count (e.g. set OMP_NUM_THREADS=1 and
MKL_NUM_THREADS=1 before the command); no thread configuration is changed by
the training implementation.

## Exact parity gate

- Same NumPy-generated original initial parameter arrays on both CPU arms,
  independent manual NumPy BPTT vs PyTorch autograd.
- Fixed synthetic split seed 369 and four common mini-batches of 16 for
  each arm, hidden width 12 and repeat depth 2.
- Compare logits, cross-entropy, accuracy, per-tensor gradients, gradient
  norm, post-Adam weights and final train-split loss/accuracy. Numerical
  comparisons use rtol 1e-9, atol 1e-11; accuracy must match exactly.
- First update in each parity fixture amplifies the gradients by 100
  to exercise global clipping; this stress adjustment is **not** used
  in the actual run. Verify the unclipped norm exceeds 1.0.
- Assert initial arrays identical; abort on nonfinite results or mismatch.
  Output maxima of observed absolute differences, version and explicit
  synthetic CPU pass label only after all checks pass.

Parity is for this exact small configuration and batches, not a proof
of universal equivalence, hardware performance or model quality. The
original overfitting results and ANC uncertainty remain unchanged.

## Portable run and receipts

Training uses the same data, minibatch schedule, learning rate, feature
mask and event/checkpoint contract. PyTorch uses explicit CPU tensors
and float64 throughout, native cross-entropy, torch.autograd.grad and
torch.optim.Adam with the same documented betas/epsilon and global
gradient clipping. NumPy initializes weights but does not perform
backpropagation or optimizer updates in the native arm. Feature generation
remains shared, input-only NumPy logic. No gradient scaling, torch pickle,
or resume support. Checkpoints are exported as detached CPU arrays in
the original NPZ format. Both arms reuse the R001 CLI verifier and R002
recording bridge; the renderer need not know how weights were computed.

New receipts include a backend field. The Torch receipt also includes the
actual gate report and source digest for torch_cpu.py. The existing
config/event schema stays CPU/float64 for compatibility with R001–R003;
backend is declared in the receipt, not independently authenticated.
The original NumPy verifier checks tensor and holdout agreement, not
backend attestation. Older R001 receipts remain readable.

## Evidence / limits

Local environment has NumPy and no Torch installation. Python syntax,
the 15 existing BounceForge tests, two new backend-boundary tests, and
the historical six checkpoint replays are checked locally. Three native
Torch tests are skipped locally; the existing CI installs CPU PyTorch,
runs the full test suite and explicitly exercises the parity CLI as
a separate mandatory step. Wait for CI before merging. No locally
observed native values or CUDA benchmark asserted.

Next R005: design bounded operator-approved **WaveLab-only** CUDA
preflight and CPU/GPU agreement protocol, with measured device/reservation
receipts and no overlap with existing Vessie GPU work. GPU execution,
FP32/mixed precision, checkpoint scaling, large-scale training, and
live construct coupling are out of scope. Human-owned release authority
and local artifact-only policy remain intact.
