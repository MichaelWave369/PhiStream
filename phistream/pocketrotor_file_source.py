"""Read and verify individual local safetensors matrix pockets.

No checkpoint downloads, full packed-tensor materialization or model loading.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re
import stat
import sys

import torch

from .safeweights import SafeTensorFile
from .pocketrotor_staging import MatrixStagingPool, MAX_POOL_BYTES

_TYPES = {"F32": (torch.float32, 4), "F16": (torch.float16, 2),
          "BF16": (torch.bfloat16, 2)}


@dataclass(frozen=True)
class MatrixPocket:
    tensor: str
    shape: tuple[int, int]
    dtype: str
    sha256_hex: str
    expert: int | None = None


class FilePocketSource:
    """Explicit trusted local shard; expected pocket digests supplied separately.

    Hash the exact bytes being converted, not a separate read of the file.
    Header shape, dtype and expert coordinates must match the caller's pocket.
    """

    def __init__(self, path, *, max_matrix_bytes=64 * 1024**2):
        if type(max_matrix_bytes) is not int or not 4 <= max_matrix_bytes <= MAX_POOL_BYTES:
            raise ValueError("invalid FP32 matrix read budget")
        if sys.byteorder != "little":
            raise RuntimeError("little-endian host required")
        self._file = SafeTensorFile(Path(path))
        self.max_matrix_bytes = max_matrix_bytes

    def _range(self, pocket):
        if (not isinstance(pocket, MatrixPocket)
                or not isinstance(pocket.tensor, str) or not pocket.tensor
                or not isinstance(pocket.shape, tuple) or len(pocket.shape) != 2
                or any(type(x) is not int or x < 1 for x in pocket.shape)
                or not isinstance(pocket.dtype, str) or pocket.dtype not in _TYPES
                or not isinstance(pocket.sha256_hex, str)
                or not re.fullmatch(r"[0-9a-f]{64}", pocket.sha256_hex)):
            raise ValueError("invalid pocket descriptor")
        entry = self._file.entries.get(pocket.tensor)
        if entry is None or entry.dtype != pocket.dtype:
            raise ValueError("missing tensor or mismatched source dtype")
        rows, cols = pocket.shape
        elements = rows * cols
        if elements * 4 > self.max_matrix_bytes:
            raise MemoryError("FP32 pocket exceeds matrix read budget")
        _, element_bytes = _TYPES[pocket.dtype]
        length = elements * element_bytes
        if pocket.expert is None:
            if entry.shape != pocket.shape:
                raise ValueError("expected exact rank-two matrix shape")
            start = entry.start
        else:
            if (type(pocket.expert) is not int or len(entry.shape) != 3
                    or entry.shape[1:] != pocket.shape
                    or not 0 <= pocket.expert < entry.shape[0]):
                raise ValueError("invalid packed expert slice")
            start = entry.start + pocket.expert * length
        if start < entry.start or start + length > entry.end:
            raise ValueError("pocket exceeds tensor bounds")
        return start, length

    def read_matrix(self, pocket):
        start, length = self._range(pocket)
        path = self._file.path
        if path.is_symlink() or not path.is_file():
            raise ValueError("expected unchanged regular local shard")
        with path.open("rb", buffering=0) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size != self._file.file_size:
                raise ValueError("shard size or type changed")
            stream.seek(start)
            payload = bytearray(length)
            view = memoryview(payload)
            offset = 0
            while offset < length:
                n = stream.readinto(view[offset:])
                if not n:
                    raise ValueError("truncated pocket payload")
                offset += n
            if sha256(payload).hexdigest() != pocket.sha256_hex:
                raise ValueError("pocket SHA256 mismatch")
        dtype, _ = _TYPES[pocket.dtype]
        return torch.frombuffer(payload, dtype=dtype).reshape(pocket.shape).to(torch.float32)

    def stage(self, pool, index, pocket):
        if not isinstance(pool, MatrixStagingPool):
            raise TypeError("expected MatrixStagingPool")
        self._range(pocket)
        if pocket.shape[0] * pocket.shape[1] > pool.elements:
            raise MemoryError("pocket exceeds staging slot")
        matrix = self.read_matrix(pocket)
        pool.stage(index, matrix)
