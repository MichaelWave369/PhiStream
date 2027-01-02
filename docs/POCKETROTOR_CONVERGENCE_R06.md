# PocketRotor Phase 09B / convergence R06

Acceptance: **original synthetic Q8S32 storage adapter only**. Actual
checkpoint, GGUF or Qwen compatibility, physical inference and quality
remain HELD_FIELD. No model loader, filesystem access, service, torch,
external implementation code, network or engine wiring.

## Explicit candidate format

scripts.pocketrotor_q8s32 implements one versioned descriptor for a
rank-two synthetic SwiGLU gate_up/down expert pocket. Row-major columns are
multiples of 32; rows/columns at most 256. Each 32-value block is exactly
36 bytes: little-endian IEEE FP32 nonnegative scale, then 32 signed int8
codes in [-127,127]. Code -128 is reserved. Scale zero is canonical
positive zero with all zero codes; nonzero blocks have a saturated
absolute code 127. Nonfinite, negative or negative-zero scale, nonfinite
decode or unrepresentable/noncanonical nonzero source scale is refused.

Encoder reads immutable exact finite F32 little-endian source bytes.
Scale is max(abs(block))/127 rounded to FP32. Codes use deterministic
nearest ties-to-even with signed range clamp. Decoder multiplies each
code by scale and rounds to finite FP32. This is lossy; original logical
weights are represented by a retained original FP32 digest, never
relabelled as decoded bytes. No arbitrary or pretrained model format.

Descriptor freezes format/schema, synthetic family, caller-declared
checkpoint SHA, tensor role/expert ID, exact shape, F32 logical and
execution precision, block-aligned byte offset/length, payload SHA,
original FP32 SHA and decoded FP32 SHA. Blob maximum 1 MiB, execution
maximum 256 KiB, exact bytes and explicit storage/execution budgets.
Decode requires expected descriptor digest and verifies selected range.
Unselected bytes are not authenticated; no whole-blob or checkpoint
identity is established. Descriptor and payload could be forged together;
decode evidence is consistency only.

review_against_source requires separately supplied original FP32 bytes,
checks their SHA, deterministic re-encoding and exact selected decoded
bytes, and reports maximum elementwise absolute error with frozen per-item
bound half-scale + 2^-22*(abs(source)+abs(decoded)) + 2^-149. This is
an elementwise synthetic check, not inference-quality evidence. Physical
allocator overhead/temporary Python values not bounded by byte accounting.
Storage bytes, original logical bytes and FP32 execution bytes are always
distinct reported quantities.

Tests cover independent known signed/tie/zero vectors and multi-row
manual struct/multiply oracle, deterministic encoding and source review,
selected-offset and unselected corruption policy, changed selected
bytes, source forgery, shape/alignment/cap/type/dtype failures, malformed
scale/code and FP32 precision range. Field and production authority NONE.
