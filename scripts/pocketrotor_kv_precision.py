"""PocketRotor Phase 09C: immutable, bounded synthetic KV precision states.

Original fixture formats, no actual decoder, model loading or network.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import struct

from scripts.pocketrotor_q8s32 import _f32, _unpack_source
from scripts.pocketrotor_e5_pilot import EXPECTED_CHECKPOINT_SHA256
from scripts.pocketrotor_routed_parity import FIXTURE, _integer, _require, _sha

SCHEMA = "PHISTREAM_KV_FIXTURE_CONTRACT_V1"
RECORD = "PHISTREAM_KV_FIXTURE_RECORD_V1"
REPORT = "PHISTREAM_KV_FIXTURE_REVIEW_V1"
SEMANTICS = "SYNTHETIC_CANONICAL_LLAMA_POST_ROPE_KEYS_VALUES"
PROFILES = ("FP32","FP16","Q8","Q4")
TOLERANCE = {"FP32":0.0,"FP16":0.003,"Q8":0.025,"Q4":0.2}
MAX_CONTEXT = 64
MAX_LAYERS = 4
MAX_HEADS = 4
MAX_HEAD_DIM = 64
MAX_RECORDS = MAX_CONTEXT*MAX_LAYERS*2
MAX_RECORD_FP32 = MAX_HEADS*MAX_HEAD_DIM*4
MAX_META = 4096
MAX_STATE_BYTES = 4*1024**2
MAX_WORKSPACE_BYTES = 16*1024**2
STATE_DIGEST_DOMAIN = b"PHISTREAM_KV_FIXTURE_STATE_V1\0"


def _json(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _hash(value):
    return sha256(value).hexdigest()


def _load_meta(raw):
    _require(type(raw) is bytes and 0<len(raw)<=MAX_META,"Bounded immutable metadata required")
    try:
        value=json.loads(raw.decode("utf-8"))
        _require(type(value) is dict and _json(value)==raw,"Canonical metadata object required")
    except (RecursionError,UnicodeError,TypeError) as exc:
        raise ValueError("Invalid metadata") from exc
    return value


def _fp32_bytes(c):
    return c["kv_heads"]*c["head_dim"]*4


def _payload_bytes(c,precision):
    h,d=c["kv_heads"],c["head_dim"]
    if precision=="FP32":return h*d*4
    if precision=="FP16":return h*d*2
    if precision=="Q8":return h*(4+d)
    if precision=="Q4":return h*(4+d//2)
    raise ValueError("Unsupported precision")


def _record_workspace(c):
    # One serial validation/conversion record, logical byte envelope.
    return 4*_fp32_bytes(c)+max(_payload_bytes(c,p) for p in PROFILES)+MAX_META


def freeze_contract(*, checkpoint_sha256, profile, layers, kv_heads, head_dim,
                    max_context, recent_tokens, retained_budget_bytes, workspace_budget_bytes):
    _require(type(checkpoint_sha256) is str and len(checkpoint_sha256)==64,
             "Bounded checkpoint digest declaration required")
    _sha(checkpoint_sha256)
    _require(checkpoint_sha256!=EXPECTED_CHECKPOINT_SHA256,"Original synthetic fixture only")
    _require(type(profile) is str and profile in PROFILES,"Unsupported optional KV precision")
    l=_integer(layers,MAX_LAYERS,"Layer count")
    h=_integer(kv_heads,MAX_HEADS,"KV heads")
    d=_integer(head_dim,MAX_HEAD_DIM,"Head dimension",minimum=2)
    _require(d%2==0,"Even head dimension required for RoPE and Q4 nibble layout")
    ctx=_integer(max_context,MAX_CONTEXT,"Fixture context")
    recent=_integer(recent_tokens,min(16,ctx),"Recent-token policy",minimum=0)
    _require(profile in ("Q8","Q4") or recent==0,"Uniform FP32/FP16 baseline has no recent window")
    c={"schema":SCHEMA,"model_family":FIXTURE,"model_semantics":SEMANTICS,
       "checkpoint_sha256_declared":checkpoint_sha256,"profile":profile,
       "layers":l,"kv_heads":h,"head_dim":d,"max_context":ctx,"recent_tokens":recent,
       "recent_precision":"FP16" if profile in ("Q8","Q4") else profile,
       "retained_budget_bytes":_integer(retained_budget_bytes,MAX_STATE_BYTES,"Retained budget",minimum=1),
       "workspace_budget_bytes":_integer(workspace_budget_bytes,MAX_WORKSPACE_BYTES,"Workspace budget",minimum=1),
       "logit_atol":TOLERANCE[profile],"greedy_parity_required":True,
       "field_acceptance":"HELD_FIELD","authority":"NONE","production_promoted":False}
    if c["workspace_budget_bytes"]<_record_workspace(c):
        raise MemoryError("Serial validation workspace policy insufficient")
    if len(_json(c))>c["retained_budget_bytes"]:
        raise MemoryError("Contract metadata exceeds retained budget")
    return c


CONTRACT_FIELDS = frozenset(("schema","model_family","model_semantics",
    "checkpoint_sha256_declared","profile","layers","kv_heads","head_dim",
    "max_context","recent_tokens","recent_precision","retained_budget_bytes",
    "workspace_budget_bytes","logit_atol","greedy_parity_required",
    "field_acceptance","authority","production_promoted"))


def _canonical_contract(declaration):
    # The caller's arbitrary keys/values are never serialized. Check the
    # complete known scalar schema, derived fields/types, then let freeze
    # validate every dynamic bound before serializing the rebuilt object.
    _require(type(declaration) is dict and len(declaration)==len(CONTRACT_FIELDS),
             "Exact contract declaration required")
    c=dict(declaration)
    _require(all(type(k) is str and len(k)<=64 for k in c)
             and set(c)==CONTRACT_FIELDS,"Unknown or oversized contract key")
    _require(type(c["profile"]) is str and c["profile"] in PROFILES,
             "Unsupported optional KV precision")
    profile=c["profile"]
    fixed={"schema":SCHEMA,"model_family":FIXTURE,"model_semantics":SEMANTICS,
           "recent_precision":"FP16" if profile in ("Q8","Q4") else profile,
           "logit_atol":TOLERANCE[profile],"greedy_parity_required":True,
           "field_acceptance":"HELD_FIELD","authority":"NONE","production_promoted":False}
    _require(all(type(c[k]) is type(v) and c[k]==v for k,v in fixed.items()),
             "Derived contract field or type mismatch")
    _require(type(c["checkpoint_sha256_declared"]) is str
             and len(c["checkpoint_sha256_declared"])==64,
             "Bounded checkpoint digest declaration required")
    fresh=freeze_contract(checkpoint_sha256=c["checkpoint_sha256_declared"],profile=profile,
                          layers=c["layers"],kv_heads=c["kv_heads"],head_dim=c["head_dim"],
                          max_context=c["max_context"],recent_tokens=c["recent_tokens"],
                          retained_budget_bytes=c["retained_budget_bytes"],
                          workspace_budget_bytes=c["workspace_budget_bytes"])
    _require(all(type(c[k]) is type(v) and c[k]==v for k,v in fresh.items()),
             "Contract drift")
    return fresh


def _contract(raw):
    fresh=_canonical_contract(_load_meta(raw))
    _require(_json(fresh)==raw,"Contract drift")
    return fresh


def _precision(c,pos,count):
    if c["profile"] in ("Q8","Q4") and pos>=count-c["recent_tokens"]:
        return "FP16"
    return c["profile"]


def _origin(c,precision):
    if precision in ("Q8","Q4") and c["recent_tokens"]>0:
        return "DEMOTED_RETAINED_FP16"
    return "INITIAL_FP32"


def _encode(raw,c,precision):
    values=_unpack_source(raw,_fp32_bytes(c))
    if precision=="FP32":
        return raw
    if precision=="FP16":
        try:
            return struct.pack(f"<{len(values)}e",*values)
        except (OverflowError,struct.error) as exc:
            raise ValueError("FP16 range exceeded; no fallback") from exc
    _require(precision in ("Q8","Q4"),"Unsupported precision")
    limit=127 if precision=="Q8" else 7
    result=bytearray()
    d=c["head_dim"]
    for head in range(c["kv_heads"]):
        row=values[head*d:(head+1)*d]
        magnitude=max(abs(v) for v in row)
        if magnitude==0:
            scale=0.0;codes=[0]*d
        else:
            scale=_f32(magnitude/limit)
            _require(scale>0,"Nonzero head scale unrepresentable")
            codes=[max(-limit,min(limit,round(v/scale))) for v in row]
            _require(max(abs(q) for q in codes)==limit,"Noncanonical head saturation")
        result.extend(struct.pack("<f",scale))
        if precision=="Q8":
            result.extend(struct.pack(f"<{d}b",*codes))
        else:
            # Code 15 is reserved; low nibble stores first signed code+7.
            result.extend(bytes((codes[i]+7)|((codes[i+1]+7)<<4) for i in range(0,d,2)))
    return bytes(result)


def _decode(payload,c,precision):
    _require(type(payload) is bytes and len(payload)==_payload_bytes(c,precision),
             "Exact immutable KV payload length required")
    count=c["kv_heads"]*c["head_dim"]
    if precision=="FP32":
        _unpack_source(payload,_fp32_bytes(c));return payload
    if precision=="FP16":
        values=struct.unpack(f"<{count}e",payload)
        _require(all(math.isfinite(v) for v in values),"Nonfinite FP16 cache value")
        return struct.pack(f"<{count}f",*values)
    limit=127 if precision=="Q8" else 7
    d=c["head_dim"];block=4+(d if precision=="Q8" else d//2)
    output=[]
    for start in range(0,len(payload),block):
        scale=struct.unpack_from("<f",payload,start)[0]
        _require(math.isfinite(scale) and scale>=0 and math.copysign(1,scale)==1,
                 "Invalid/noncanonical KV scale")
        if precision=="Q8":
            codes=struct.unpack_from(f"<{d}b",payload,start+4)
            _require(-128 not in codes,"Reserved Q8 code")
        else:
            nib=[n for v in payload[start+4:start+block] for n in (v&15,v>>4)]
            _require(15 not in nib,"Reserved Q4 code")
            codes=tuple(v-7 for v in nib)
        if scale==0:
            _require(not any(codes),"Zero scale requires zero codes")
        else:
            _require(max(abs(v) for v in codes)==limit,"Noncanonical nonzero KV head")
        output.extend(_f32(scale*q) for q in codes)
    return struct.pack(f"<{count}f",*output)


def _metadata(c,pos,layer,role,precision,source_sha,input_sha,payload_sha,decoded_sha):
    return {"schema":RECORD,"checkpoint_sha256_declared":c["checkpoint_sha256_declared"],
            "model_semantics":c["model_semantics"],"position":pos,"layer":layer,
            "role":role,"kv_heads":c["kv_heads"],"head_dim":c["head_dim"],"precision":precision,
            "encoding_origin":_origin(c,precision),
            "logical_source_fp32_sha256":source_sha,"encoding_input_fp32_sha256":input_sha,
            "payload_sha256":payload_sha,"decoded_fp32_sha256":decoded_sha,
            "payload_bytes":_payload_bytes(c,precision),"decoded_fp32_bytes":_fp32_bytes(c)}


@dataclass(frozen=True)
class KVRecord:
    metadata:bytes
    payload:bytes


@dataclass(frozen=True)
class KVFixtureState:
    contract:bytes
    records:tuple[KVRecord,...]


def state_sha256(state):
    _require(type(state) is KVFixtureState and type(state.contract) is bytes
             and 0<len(state.contract)<=MAX_META and type(state.records) is tuple
             and len(state.records)<=MAX_RECORDS,"Bounded immutable KV state required")
    # Stream fixed-size digests, no context-sized digest list allocation.
    digest=sha256(STATE_DIGEST_DOMAIN)
    digest.update(sha256(state.contract).digest())
    digest.update(struct.pack("<I",len(state.records)))
    for rec in state.records:
        _require(type(rec) is KVRecord and type(rec.metadata) is bytes
                 and 0<len(rec.metadata)<=MAX_META and type(rec.payload) is bytes
                 and 0<len(rec.payload)<=MAX_RECORD_FP32,"Bounded immutable record required")
        digest.update(sha256(rec.metadata).digest())
        digest.update(sha256(rec.payload).digest())
    return digest.hexdigest()


def begin(contract,expected_contract_sha256):
    canonical=_canonical_contract(contract)
    raw=_json(canonical)
    _require(_sha(expected_contract_sha256)==_hash(raw),"Contract digest mismatch")
    return KVFixtureState(raw,())


def _meta_bytes(c,pos,layer,role,precision):
    return len(_json(_metadata(c,pos,layer,role,precision,*["a"*64]*4)))


def _make(c,pos,layer,role,precision,source_sha,source):
    payload=_encode(source,c,precision)
    decoded=_decode(payload,c,precision)
    return KVRecord(_json(_metadata(c,pos,layer,role,precision,source_sha,
                                   _hash(source),_hash(payload),_hash(decoded))),payload)


def _stats(state,c):
    payload=sum(len(r.payload) for r in state.records)
    metadata=len(state.contract)+sum(len(r.metadata) for r in state.records)
    counts={p:0 for p in PROFILES}
    for record in state.records:
        counts[_load_meta(record.metadata)["precision"]]+=1
    return {"positions":len(state.records)//(2*c["layers"]),
            "retained_payload_bytes":payload,"canonical_metadata_overhead_bytes":metadata,
            "logical_retained_total_bytes":payload+metadata,"precision_record_counts":counts,
            "equivalent_fp32_payload_bytes":len(state.records)*_fp32_bytes(c)}


def _validate(state,expected_state_sha):
    _require(_sha(expected_state_sha)==state_sha256(state),"KV state digest mismatch")
    c=_contract(state.contract)
    group=2*c["layers"]
    _require(len(state.records)%group==0 and len(state.records)//group<=c["max_context"],
             "Incomplete or out-of-range KV positions")
    count=len(state.records)//group
    if len(state.contract)+sum(len(r.metadata)+len(r.payload) for r in state.records)>c["retained_budget_bytes"]:
        raise MemoryError("Retained state exceeds serialized byte budget")
    validation_workspace=_record_workspace(c)+len(state.contract)+sum(len(r.metadata) for r in state.records)
    if validation_workspace>c["workspace_budget_bytes"]:
        raise MemoryError("Serialized validation workspace cap before decoding")
    meta=[]
    for i,rec in enumerate(state.records):
        pos=i//group;layer=(i%group)//2;role=("key","value")[i%2]
        precision=_precision(c,pos,count)
        m=_load_meta(rec.metadata)
        source=_sha(m["logical_source_fp32_sha256"])
        inp=_sha(m["encoding_input_fp32_sha256"])
        decoded=_decode(rec.payload,c,precision)  # serial one-record validation
        if _origin(c,precision)=="INITIAL_FP32":
            _require(inp==source,"Initial encoding source identity mismatch")
        if precision=="FP32":
            _require(source==_hash(decoded),"Exact FP32 source mismatch")
        expected=_metadata(c,pos,layer,role,precision,source,inp,_hash(rec.payload),_hash(decoded))
        _require(_json(expected)==rec.metadata,"Position/layer/role/precision/identity metadata mismatch")
        meta.append(m)
    return c,count,meta


def append(state,expected_state_sha,*,position,layers):
    """Return new immutable state; never mutate or authorize the previous state.

    Retained cap is per returned state. Caller-held old snapshots and the
    Python allocator are not an aggregate process bound.
    """
    c,count,meta=_validate(state,expected_state_sha)
    _require(type(position) is int and position==count and count<c["max_context"],
             "Stale/gapped position or context cap")
    _require(type(layers) is list and len(layers)==c["layers"],"Complete ordered layers required")
    layers=tuple(layers)
    _require(len(layers)==c["layers"],"Layer roster changed during snapshot")
    incoming=[]
    for layer in layers:
        _require(type(layer) is dict and set(layer)=={"key_fp32","value_fp32"},"Exact key/value record required")
        pair=(layer["key_fp32"],layer["value_fp32"])
        _require(all(type(raw) is bytes and len(raw)==_fp32_bytes(c) for raw in pair),
                 "Exact immutable per-layer/head FP32 shape required")
        incoming.extend(pair)
    next_count=count+1
    changed=[i for i,m in enumerate(meta) if _precision(c,m["position"],next_count)!=m["precision"]]
    # Preflight exact serialized retained bytes and separate logical transient
    # representations BEFORE creating new record payloads or demotion copies.
    retained=len(state.contract)
    future_metadata=len(state.contract)
    affected=0
    for i,rec in enumerate(state.records):
        m=meta[i]
        if i in changed:
            p=_precision(c,m["position"],next_count)
            metadata_size=_meta_bytes(c,m["position"],m["layer"],m["role"],p)
            size=_payload_bytes(c,p)+metadata_size
            future_metadata+=metadata_size
            affected+=size;retained+=size
        else:
            retained+=len(rec.metadata)+len(rec.payload)
            future_metadata+=len(rec.metadata)
    current_precision=_precision(c,position,next_count)
    for i in range(len(incoming)):
        role=("key","value")[i%2]
        metadata_size=_meta_bytes(c,position,i//2,role,current_precision)
        size=_payload_bytes(c,current_precision)+metadata_size
        future_metadata+=metadata_size
        affected+=size;retained+=size
    if retained>c["retained_budget_bytes"]:
        raise MemoryError("New state serialized retention cap before encoding")
    current_metadata=len(state.contract)+sum(len(r.metadata) for r in state.records)
    validation_workspace=_record_workspace(c)+max(current_metadata,future_metadata)
    scratch=validation_workspace+sum(len(raw) for raw in incoming)+len(changed)*_fp32_bytes(c)+2*affected
    if scratch>c["workspace_budget_bytes"]:
        raise MemoryError("Append/demotion logical transient budget before encoding")
    records=list(state.records)
    for i in changed:
        m=meta[i]
        _require(m["precision"]=="FP16","Only retained recent FP16 can age to quantized precision")
        raw=_decode(records[i].payload,c,"FP16")
        records[i]=_make(c,m["position"],m["layer"],m["role"],
                         _precision(c,m["position"],next_count),m["logical_source_fp32_sha256"],raw)
    for i,raw in enumerate(incoming):
        records.append(_make(c,position,i//2,("key","value")[i%2],
                             current_precision,_hash(raw),raw))
    out=KVFixtureState(state.contract,tuple(records));digest=state_sha256(out)
    del meta  # do not retain both full validation metadata projections
    _validate(out,digest)
    stats=_stats(out,c)
    _require(stats["logical_retained_total_bytes"]==retained,"Serialized retained accounting mismatch")
    return out,dict(stats,schema=REPORT,status="SYNTHETIC_KV_PRECISION_STATE_ONLY",
                    prior_state_sha256=expected_state_sha,state_sha256=digest,
                    demoted_records=len(changed),transient_workspace_estimate_bytes=scratch,
                    serialized_validation_workspace_estimate_bytes=validation_workspace,
                    state_bound_is_per_returned_state=True,global_allocator_bound=False,
                    source_authentication_verified=False,quality_verified=False,
                    model_execution=False,field_acceptance="HELD_FIELD",authority="NONE",
                    production_promoted=False)


def read_record(state,expected_state_sha,*,position,layer,role,decode_budget_bytes):
    _require(type(state) is KVFixtureState,"Expected immutable fixture state")
    c=_contract(state.contract)
    _integer(decode_budget_bytes,MAX_RECORD_FP32,"Decode output budget",minimum=0)
    if _fp32_bytes(c)>decode_budget_bytes:
        raise MemoryError("Separate FP32 decode output cap")
    c,count,meta=_validate(state,expected_state_sha)
    _integer(position,count-1,"Read position",minimum=0)
    _integer(layer,c["layers"]-1,"Read layer",minimum=0)
    _require(role in ("key","value"),"Read role")
    index=2*(position*c["layers"]+layer)+(role=="value")
    rec=state.records[index];m=meta[index]
    return _decode(rec.payload,c,m["precision"]),dict(m)


def review_record_source(state,expected_state_sha,*,position,layer,role,
                         original_fp32,decode_budget_bytes):
    """Check chain from separately supplied original through any FP16 demotion."""
    decoded,m=read_record(state,expected_state_sha,position=position,layer=layer,role=role,
                          decode_budget_bytes=decode_budget_bytes)
    c=_contract(state.contract)
    original=_unpack_source(original_fp32,_fp32_bytes(c))
    _require(_hash(original_fp32)==m["logical_source_fp32_sha256"],"Original source digest mismatch")
    encoded_input=original_fp32
    if m["encoding_origin"]=="DEMOTED_RETAINED_FP16":
        encoded_input=_decode(_encode(original_fp32,c,"FP16"),c,"FP16")
    _require(_hash(encoded_input)==m["encoding_input_fp32_sha256"],"Encoding input chain mismatch")
    payload=_encode(encoded_input,c,m["precision"])
    _require(_hash(payload)==m["payload_sha256"] and _decode(payload,c,m["precision"])==decoded,
             "Deterministic source chain mismatch")
    values=struct.unpack(f"<{len(original)}f",decoded)
    return {"schema":REPORT,"status":"SUPPLIED_SYNTHETIC_SOURCE_CHAIN_CORRESPONDENCE",
            "precision":m["precision"],"encoding_origin":m["encoding_origin"],
            "source_sha256":m["logical_source_fp32_sha256"],
            "encoding_input_sha256":m["encoding_input_fp32_sha256"],
            "max_abs_original_element_error":max(abs(a-b) for a,b in zip(original,values)),
            "source_authentication_verified":False,"quality_verified":False,
            "field_acceptance":"HELD_FIELD","authority":"NONE"}


def review_fixture_logits(state,expected_state_sha,*,reference_fp32,candidate_fp32):
    """Caller-supplied tiny fixture logits; output HOLD if error or greedy differs."""
    c,_,_=_validate(state,expected_state_sha)
    _require(type(reference_fp32) is bytes and 4<=len(reference_fp32)<=1024
             and len(reference_fp32)%4==0,"Bounded fixture logit payload")
    reference=_unpack_source(reference_fp32,len(reference_fp32))
    candidate=_unpack_source(candidate_fp32,len(reference_fp32))
    error=max(abs(a-b) for a,b in zip(reference,candidate))
    ref_id=reference.index(max(reference));cand_id=candidate.index(max(candidate))
    within=error<=c["logit_atol"];greedy=ref_id==cand_id
    return {"schema":REPORT,"status":"WITHIN_FIXTURE_TOLERANCE" if within and greedy else "QUALITY_REGRESSION_HELD",
            "profile":c["profile"],"state_sha256":expected_state_sha,
            "reference_logits_sha256":_hash(reference_fp32),"candidate_logits_sha256":_hash(candidate_fp32),
            "logit_atol":c["logit_atol"],"max_abs_logit_error":error,
            "within_logit_tolerance":within,"reference_greedy_id":ref_id,
            "candidate_greedy_id":cand_id,"greedy_equal":greedy,
            "logits_provenance":"caller-declared-fixture-only","model_quality_verified":False,
            "field_acceptance":"HELD_FIELD","authority":"NONE","production_promoted":False}
