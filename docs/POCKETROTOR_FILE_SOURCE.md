# PocketRotor Phase 06B — file-backed matrix pockets

Add an opt-in source for the existing MatrixStagingPool. Reuses the existing
SafeTensorFile header validation. Each read materializes just one rank-two
matrix or one axis-zero rank-three expert slice, not the full packed tensor.
F32, F16 and BF16 source bytes are supported; conversion is to FP32.
No GGUF, quantized formats, model execution or automatic checkpoint download.

~~~python
from phistream.pocketrotor_file_source import FilePocketSource, MatrixPocket
from phistream.pocketrotor_staging import MatrixStagingPool

# Caller supplies a trusted local shard and independently obtained digest.
# Example names/dimensions are illustrative.
source = FilePocketSource("local.safetensors", max_matrix_bytes=64*1024**2)
pocket = MatrixPocket("example.experts.down_proj", (1024, 512),
                      "BF16", expected_sha256, expert=7)
with MatrixStagingPool(slots=2, elements=1024*512,
                       host_budget=4*1024**2, device_budget=4*1024**2) as pool:
    source.stage(pool, 0, pocket)
    result = pool.matvec(0, vector)  # caller supplies matching CPU FP32 vector
~~~

The descriptor binds the selected tensor name, shape, source dtype, expert
index and expected SHA256 of the exact serialized slice. The caller is
responsible for establishing descriptor provenance independently. The reader
hashes the bytes it actually converts before staging; it does not first hash
one read and then execute a second read. No full checkpoint identity or
signature is authenticated. Use only trusted, stable local files. This is
not a sandbox against concurrent adversarial filesystem replacement.

Bounds and the FP32 output byte budget are checked before payload allocation.
A half-precision source may temporarily occupy both raw and converted
storage; staging allocates its own buffers. The source budget caps one FP32
matrix, not total RAM, allocator usage or transient memory. Reads are ordinary
file reads, possibly served from OS cache; no direct NVMe or GPU-direct IO.
Source matrices own their memory and writes do not modify the file.

CPU synthetic tests cover packed offsets, exact FP16/BF16 conversion, actual
file-to-matvec parity, buffer reuse, corruption rejection before staging,
bounds and truncation. CUDA operation uses the existing pool; no new hardware
measurement is claimed. Next gate: a controlled sequential versus
double-buffered file-to-compute schedule with independent output parity,
explicit byte budgets and local operator evidence.

Ledger Above Ego.
