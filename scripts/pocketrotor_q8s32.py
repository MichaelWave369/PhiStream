"""PocketRotor Phase 09B: bounded original Q8S32 synthetic pocket storage.

No filesystem loader, model, GGUF, external format, torch or network.
Input/output are immutable byte buffers. Format is local to this candidate.
"""
from __future__ import annotations

from hashlib import sha256
import math
import struct

from scripts.pocketrotor_e5_pilot import EXPECTED_CHECKPOINT_SHA256
from scripts.pocketrotor_routed_parity import FIXTURE, _integer, _require, _sha, plan_sha256

SCHEMA = "PHISTREAM_Q8S32_POCKET_V1"
RECEIPT = "PHISTREAM_Q8S32_REVIEW_V1"
FORMAT = "Q8S32-LE-F32-SCALE-INT8"
BLOCK_ELEMENTS = 32
BLOCK_BYTES = 36
MAX_DIM = 256
MAX_EXECUTION_BYTES = MAX_DIM*MAX_DIM*4
MAX_BLOB_BYTES = 1024**2
FIELDS = {"schema","format","model_family","checkpoint_sha256_declared",
          "tensor","expert_id","shape","source_dtype","execution_dtype",
          "offset","storage_bytes","source_bytes","execution_bytes",
          "payload_sha256","logical_source_fp32_sha256","decoded_fp32_sha256"}


def _digest_bytes(value):
    return sha256(value).hexdigest()


def _shape(shape):
    _require(type(shape) is list and len(shape)==2,"Rank-two row-major shape required")
    rows=_integer(shape[0],MAX_DIM,"Matrix rows")
    cols=_integer(shape[1],MAX_DIM,"Matrix columns")
    _require(cols%BLOCK_ELEMENTS==0,"Each matrix row must align to 32-value blocks")
    count=rows*cols
    return rows,cols,count,count*4,(count//BLOCK_ELEMENTS)*BLOCK_BYTES


def _identity(checkpoint_sha256,tensor,expert_id):
    _sha(checkpoint_sha256)
    _require(checkpoint_sha256!=EXPECTED_CHECKPOINT_SHA256,"Synthetic fixture only")
    _require(tensor in ("gate_up","down"),"Unsupported synthetic pocket tensor role")
    _integer(expert_id,31,"Expert ID",minimum=0)


def _offset(offset,storage):
    _integer(offset,MAX_BLOB_BYTES,"Pocket offset",minimum=0)
    _require(offset%BLOCK_BYTES==0 and offset+storage<=MAX_BLOB_BYTES,
             "Packed block alignment or blob bounds")


def _budget(value,required,cap,label):
    _integer(value,cap,label,minimum=0)
    if required>value:
        raise MemoryError(label+" exceeded")


def _f32(value):
    try:
        out=struct.unpack("<f",struct.pack("<f",value))[0]
    except (OverflowError,struct.error) as exc:
        raise ValueError("FP32 range exceeded") from exc
    _require(math.isfinite(out),"Nonfinite FP32 value")
    return out


def _unpack_source(source,required):
    _require(type(source) is bytes and len(source)==required,"Exact immutable FP32 source bytes required")
    values=struct.unpack(f"<{required//4}f",source)
    _require(all(math.isfinite(v) for v in values),"Nonfinite logical FP32 source")
    return values


def _encode_blocks(values):
    payload=bytearray()
    for start in range(0,len(values),BLOCK_ELEMENTS):
        block=values[start:start+BLOCK_ELEMENTS]
        magnitude=max(abs(v) for v in block)
        if magnitude==0:
            scale=0.0
            codes=[0]*BLOCK_ELEMENTS
        else:
            scale=_f32(magnitude/127)
            _require(scale>0.0,"Nonzero FP32 source has unrepresentable positive scale")
            # Deterministic ties-to-even, saturate only the signed code range.
            codes=[max(-127,min(127,round(v/scale))) for v in block]
            _require(max(abs(q) for q in codes)==127,"Noncanonical saturation")
        payload.extend(struct.pack("<f32b",scale,*codes))
    return bytes(payload)


def _decode_blocks(payload,execution_bytes):
    result=bytearray()
    for offset in range(0,len(payload),BLOCK_BYTES):
        scale,*codes=struct.unpack_from("<f32b",payload,offset)
        _require(math.isfinite(scale) and scale>=0 and math.copysign(1,scale)==1,
                 "Invalid or noncanonical scale")
        _require(-128 not in codes,"Reserved signed code -128")
        if scale==0:
            _require(not any(codes),"Zero scale requires all zero codes")
        else:
            _require(max(abs(q) for q in codes)==127,"Noncanonical nonzero block")
        values=[_f32(scale*q) for q in codes]
        result.extend(struct.pack("<32f",*values))
    _require(len(result)==execution_bytes,"Decoded execution byte count mismatch")
    return bytes(result)


def encode_pocket(source_fp32, *, checkpoint_sha256, tensor, expert_id, shape,
                  offset=0, storage_budget, execution_budget):
    """Original synthetic encoding; source digest retained, output is lossy."""
    _identity(checkpoint_sha256,tensor,expert_id)
    rows,cols,_,execution,storage=_shape(shape)
    _offset(offset,storage)
    _budget(storage_budget,storage,MAX_BLOB_BYTES,"Storage budget")
    _budget(execution_budget,execution,MAX_EXECUTION_BYTES,"Execution budget")
    values=_unpack_source(source_fp32,execution)
    payload=_encode_blocks(values)
    decoded=_decode_blocks(payload,execution)
    descriptor={"schema":SCHEMA,"format":FORMAT,"model_family":FIXTURE,
                "checkpoint_sha256_declared":checkpoint_sha256,
                "tensor":tensor,"expert_id":expert_id,"shape":[rows,cols],
                "source_dtype":"F32-LE","execution_dtype":"F32-LE","offset":offset,
                "storage_bytes":storage,"source_bytes":execution,"execution_bytes":execution,
                "payload_sha256":_digest_bytes(payload),
                "logical_source_fp32_sha256":_digest_bytes(source_fp32),
                "decoded_fp32_sha256":_digest_bytes(decoded)}
    return payload,descriptor


def _checked_descriptor(descriptor,expected_descriptor_sha256):
    _require(type(descriptor) is dict,"Expected plain pocket descriptor")
    # Snapshot the only nested mutable field BEFORE hashing the exact object
    # used by all later checks/reads. Caller mutations cannot change it later.
    descriptor=dict(descriptor)
    _require(set(descriptor)==FIELDS,"Unexpected or missing pocket descriptor fields")
    _require(type(descriptor["shape"]) is list,"Expected plain shape list")
    descriptor["shape"]=list(descriptor["shape"])
    _require(_sha(expected_descriptor_sha256)==plan_sha256(descriptor),
             "Pocket descriptor digest mismatch")
    _require(descriptor["schema"]==SCHEMA and descriptor["format"]==FORMAT
             and descriptor["model_family"]==FIXTURE,
             "Unsupported storage schema, format or model family")
    _identity(descriptor["checkpoint_sha256_declared"],descriptor["tensor"],descriptor["expert_id"])
    _,_,_,execution,storage=_shape(descriptor["shape"])
    _offset(descriptor["offset"],storage)
    _require(descriptor["source_dtype"]==descriptor["execution_dtype"]=="F32-LE",
             "Unsupported logical or execution dtype")
    for key,expected in (("storage_bytes",storage),("source_bytes",execution),
                         ("execution_bytes",execution)):
        _require(type(descriptor[key]) is int and descriptor[key]==expected,
                 "Declared source/storage/execution byte count mismatch")
    for key in ("payload_sha256","logical_source_fp32_sha256","decoded_fp32_sha256"):
        _sha(descriptor[key])
    return descriptor


def decode_pocket(blob, descriptor, expected_descriptor_sha256, *, execution_budget):
    """Decode only the declared immutable selected range, after all caps."""
    d=_checked_descriptor(descriptor,expected_descriptor_sha256)
    _budget(execution_budget,d["execution_bytes"],MAX_EXECUTION_BYTES,"Execution budget")
    _require(type(blob) is bytes and 0<len(blob)<=MAX_BLOB_BYTES and len(blob)%BLOCK_BYTES==0,
             "Require immutable bounded aligned blob")
    end=d["offset"]+d["storage_bytes"]
    _require(end<=len(blob),"Selected pocket exceeds supplied storage")
    payload=blob[d["offset"]:end]
    _require(_digest_bytes(payload)==d["payload_sha256"],"Selected payload SHA256 mismatch")
    decoded=_decode_blocks(payload,d["execution_bytes"])
    _require(_digest_bytes(decoded)==d["decoded_fp32_sha256"],"Decoded FP32 SHA256 mismatch")
    return decoded,{"schema":RECEIPT,"status":"SYNTHETIC_Q8S32_DECODE_ONLY",
                    "descriptor_sha256":expected_descriptor_sha256,
                    "checkpoint_sha256_declared":d["checkpoint_sha256_declared"],
                    "logical_source_fp32_sha256_declared":d["logical_source_fp32_sha256"],
                    "selected_payload_sha256":d["payload_sha256"],
                    "decoded_fp32_sha256":d["decoded_fp32_sha256"],
                    "selected_storage_payload_bytes":len(payload),
                    "logical_source_fp32_bytes":d["source_bytes"],
                    "execution_fp32_bytes":len(decoded),
                    "source_digest_verified_against_supplied_bytes":False,
                    "whole_blob_hash_verified":False,"source_authentication_verified":False,
                    "allocation_bound_is_logical_only":True,"model_execution":False,
                    "production_promoted":False,"field_acceptance":"HELD_FIELD",
                    "authority":"NONE"}


def review_against_source(blob, descriptor, expected_descriptor_sha256, *,
                          original_fp32, execution_budget):
    """Verify exact supplied source and deterministic encoding; report error.

    A matching declaration is content correspondence, not checkpoint identity
    or real-model quality. No field acceptance is conferred.
    """
    d=_checked_descriptor(descriptor,expected_descriptor_sha256)
    _budget(execution_budget,d["execution_bytes"],MAX_EXECUTION_BYTES,"Execution budget")
    original=_unpack_source(original_fp32,d["source_bytes"])
    _require(_digest_bytes(original_fp32)==d["logical_source_fp32_sha256"],
             "Supplied logical source SHA256 mismatch")
    decoded,receipt=decode_pocket(blob,d,expected_descriptor_sha256,execution_budget=execution_budget)
    payload=blob[d["offset"]:d["offset"]+d["storage_bytes"]]
    _require(_encode_blocks(original)==payload,"Payload differs from deterministic source encoding")
    values=struct.unpack(f"<{len(decoded)//4}f",decoded)
    max_error=max_bound=0.0
    for i,(source,value) in enumerate(zip(original,values)):
        scale=struct.unpack_from("<f",payload,(i//BLOCK_ELEMENTS)*BLOCK_BYTES)[0]
        # Frozen half-step quantization bound plus conservative FP32
        # representation allowance. This is elementwise, not model quality.
        bound=scale/2 + (abs(source)+abs(value))*2**-22 + 2**-149
        err=abs(source-value)
        _require(err<=bound,"Source quantization error exceeds frozen bound")
        max_error=max(max_error,err)
        max_bound=max(max_bound,bound)
    return dict(receipt,status="SYNTHETIC_Q8S32_SOURCE_CORRESPONDENCE",
                source_digest_verified_against_supplied_bytes=True,
                deterministic_encoding_verified=True,
                quantization_error_rule="half-scale+2^-22*(abs(source)+abs(decoded))+2^-149",
                max_abs_element_error=max_error,max_element_error_bound=max_bound)
