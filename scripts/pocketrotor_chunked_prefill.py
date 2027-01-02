"""PocketRotor Phase 09A: bounded segmented prefill, tiny CPU fixtures only."""
from __future__ import annotations

import math
from threading import Lock

from scripts.pocketrotor_routed_parity import _integer, _require, _sha

MAX_SEGMENT = 24
MAX_FIELD_PROMPT = 2048
MAX_FIXTURE_PROMPT = 64
MAX_FIXTURE_BYTES = 1024**2
MAX_POLICY_BYTES = 64*1024**3
FIELD_TARGETS = (128,512,2048)
CONTINUATION = 31
PLAN = "PHISTREAM_SEGMENTED_PREFILL_FIELD_PLAN_V1"
RECEIPT = "PHISTREAM_SEGMENTED_PREFILL_CPU_FIXTURE_V1"
RTOL = ATOL = 1e-5


def workspace_estimate(*, hidden, intermediate, heads, kv_heads, layers, vocab,
                       prompt_tokens, chunk_size, continuation_tokens=0):
    """Finite shape-only byte accounting, no allocations or hardware query."""
    d=_integer(hidden,16384,"Hidden width")
    f=_integer(intermediate,65536,"Intermediate width")
    h=_integer(heads,256,"Head count")
    kv=_integer(kv_heads,256,"KV head count")
    l=_integer(layers,256,"Layer count")
    v=_integer(vocab,1048576,"Vocabulary")
    n=_integer(prompt_tokens,MAX_FIELD_PROMPT,"Prompt length")
    c=min(_integer(chunk_size,MAX_SEGMENT,"Chunk size"),n)
    tail=_integer(continuation_tokens,CONTINUATION,"Continuation",minimum=0)
    _require(d%h==0 and h%kv==0 and d//h%2==0,"Unsupported GQA/RoPE geometry")
    dh=d//h
    # The largest attention score/mask has chunk rows and at most n
    # prefix columns. K/V stack and GQA expansion grow linearly in n.
    score_elements=h*c*n
    score_and_mask=4*4*score_elements + 2*c*n
    prefix_kv=4*2*n*dh*(kv+h)
    all_hidden=4*4*n*d
    chunk_activations=4*c*(16*d+8*f+8*kv*dh)
    all_logits=4*3*n*v
    extra=score_and_mask+prefix_kv+all_hidden+chunk_activations+all_logits
    retained_kv=4*2*l*(n+tail)*kv*dh
    return {"prompt_tokens":n,"continuation_tokens":tail,"required_context_tokens":n+tail,
            "chunk_size":chunk_size,"largest_query_rows":c,
            "max_attention_score_elements":score_elements,
            "score_mask_workspace_estimate_bytes":score_and_mask,
            "prefix_kv_stack_and_gqa_estimate_bytes":prefix_kv,
            "full_prompt_hidden_estimate_bytes":all_hidden,
            "chunk_activation_estimate_bytes":chunk_activations,
            "full_prompt_logits_estimate_bytes":all_logits,
            "retained_kv_fp32_estimate_bytes":retained_kv,
            "extra_workspace_estimate_bytes":extra,
            "workspace_and_kv_estimate_bytes":extra+retained_kv,
            "hard_allocator_bound":False}


def field_plan(*, checkpoint_sha256, runtime_source_sha256, reference_sha256,
               max_context, workspace_budget_bytes, hidden, intermediate, heads,
               kv_heads, layers, vocab, chunk_size=16):
    """Plan the three longer contexts, never execute them."""
    checkpoint=_sha(checkpoint_sha256)
    runtime=_sha(runtime_source_sha256)
    reference=_sha(reference_sha256)
    context=_integer(max_context,2**24,"Checkpoint context")
    budget=_integer(workspace_budget_bytes,MAX_POLICY_BYTES,"Workspace policy budget")
    layout=dict(hidden=hidden,intermediate=intermediate,heads=heads,
                kv_heads=kv_heads,layers=layers,vocab=vocab)
    rows=[]
    for n in FIELD_TARGETS:
        estimate=workspace_estimate(**layout,prompt_tokens=n,chunk_size=chunk_size,
                                    continuation_tokens=CONTINUATION)
        reasons=[]
        if estimate["required_context_tokens"]>context:
            reasons.append("CHECKPOINT_CONTEXT_LIMIT")
        if estimate["workspace_and_kv_estimate_bytes"]>budget:
            reasons.append("WORKSPACE_POLICY_LIMIT")
        rows.append({"status":"HELD_FIELD","blocking_limits":reasons,
                     "needs_fresh_memory_preflight":True,"estimate":estimate})
    plan={"schema":PLAN,"model_family":"canonical-llama",
          "checkpoint_sha256_declared":checkpoint,"runtime_source_sha256_declared":runtime,
          "full_frozen_reference_trace_sha256_declared":reference,
          "layout_declared":layout,"checkpoint_context_limit":context,
          "workspace_budget_bytes":budget,"cases":rows,
          "reference_requirement":"exact prompt IDs, all prompt positions, and 31 teacher-forced continuation IDs/logits",
          "rtol":RTOL,"atol":ATOL,"status":"HELD_FIELD_PROTOCOL_ONLY",
          "model_execution":False,"reference_parity_verified":False,
          "production_promoted":False,"authority":"NONE"}
    return plan


class FixtureContinuation:
    """Candidate-local bounded continuation facade, not a security sandbox.

    The underlying original SINGLE engine is not returned. The supported
    API exposes only bounded step, position, and separately budgeted KV
    snapshot copies. No reset/generate entry point or automatic reapproval.
    Every API state read or mutation has a nonblocking exclusive guard.
    """
    __slots__ = ("__engine", "__position", "__end", "__invalidated", "__lock")

    def __init__(self, engine, prompt_tokens, continuation_tokens):
        _integer(prompt_tokens,MAX_FIXTURE_PROMPT,"Fixture prompt length")
        _integer(continuation_tokens,CONTINUATION,"Fixture suffix cap",minimum=0)
        _require(engine.position==prompt_tokens,"Fixture engine position mismatch")
        self.__engine = engine
        self.__position = prompt_tokens
        self.__end = prompt_tokens + continuation_tokens
        self.__invalidated = False
        self.__lock = Lock()

    def __acquire(self):
        if not self.__lock.acquire(blocking=False):
            raise RuntimeError("Fixture continuation BUSY")

    @property
    def position(self):
        self.__acquire()
        try:
            return self.__position
        finally:
            self.__lock.release()

    @property
    def remaining(self):
        self.__acquire()
        try:
            return self.__end - self.__position
        finally:
            self.__lock.release()

    def step(self, token):
        self.__acquire()
        try:
            if self.__invalidated:
                raise RuntimeError("Fixture continuation invalidated")
            if self.__position >= self.__end:
                raise ValueError("Approved fixture continuation cap exhausted")
            if self.__engine.position != self.__position:
                self.__invalidated = True
                raise RuntimeError("Fixture continuation state changed")
            try:
                result = self.__engine.step(token)  # exact original SINGLE implementation
                if self.__engine.position != self.__position+1:
                    raise RuntimeError("Fixture continuation position mismatch")
                self.__position += 1
                return result
            except BaseException:
                self.__invalidated = True
                raise
        finally:
            self.__lock.release()

    def kv_snapshot(self, *, max_copy_bytes):
        """Explicit separately bounded fixture inspection, fresh copies only."""
        self.__acquire()
        try:
            _integer(max_copy_bytes, MAX_POLICY_BYTES, "KV inspection copy budget")
            if self.__invalidated:
                raise RuntimeError("Fixture continuation invalidated")
            keys, values = self.__engine.keys,self.__engine.values
            _require(self.__engine.position == self.__position and len(keys)==len(values) and
                     all(len(row)==self.__position for row in keys+values),
                     "Fixture continuation KV shape changed")
            required = sum(x.numel()*x.element_size() for row in keys+values for x in row)
            if required > max_copy_bytes:
                raise MemoryError("KV inspection copy budget exceeded")
            return (tuple(tuple(x.clone() for x in row) for row in keys),
                    tuple(tuple(x.clone() for x in row) for row in values))
        finally:
            self.__lock.release()


def approved_chunked_fixture(checkpoint, prompt, *, chunk_size,
                              workspace_budget_bytes, continuation_tokens=0,
                              approve_fixture=False, device="cpu",
                              capacity_mib=16,reserve_mib=1,max_tensor_mib=1,
                              head_rows=128):
    """Return bounded continuation facade + full prompt logits.

    Explicit opt-in, original tiny declared synthetic CPU fixture bounds.
    No API for executing the field plan, no automatic fallback.
    """
    if approve_fixture is not True:
        raise PermissionError("Explicit tiny CPU fixture approval required")
    _require(device=="cpu","CPU fixture only; no implicit engine fallback")
    _require(type(prompt) is list and 1<=len(prompt)<=MAX_FIXTURE_PROMPT
             and all(type(t) is int and t>=0 for t in prompt),"Invalid fixture prompt")
    prompt=list(prompt)
    _integer(chunk_size,MAX_SEGMENT,"Chunk size")
    _integer(continuation_tokens,CONTINUATION,"Continuation",minimum=0)
    budget=_integer(workspace_budget_bytes,MAX_POLICY_BYTES,"Workspace budget")
    _integer(head_rows,256,"Head rows")
    import torch
    from torch.nn import functional as F
    from phistream.llama import LAYER_NAMES,LlamaSettings,StreamingLlama,_llama_rope,_rms
    from phistream.safeweights import LocalCheckpoint
    from phistream.memory import memory_preflight,refuse_blocked

    _require(type(checkpoint) is LocalCheckpoint,"Explicit locally prepared fixture metadata required")
    cfg=LlamaSettings.from_checkpoint(checkpoint)
    _require(cfg.dim<=64 and cfg.intermediate<=128 and cfg.vocab<=256
             and cfg.layers<=4 and cfg.max_context<=256 and len(checkpoint.files)<=4
             and sum(part.file_size for part in checkpoint.files.values())<=MAX_FIXTURE_BYTES,
             "Only tiny declared synthetic canonical Llama fixture eligible")
    n=len(prompt)
    context=n+continuation_tokens
    _require(context<=cfg.max_context and all(t<cfg.vocab for t in prompt),
             "Prompt/continuation exceeds context or vocabulary")
    estimate=workspace_estimate(hidden=cfg.dim,intermediate=cfg.intermediate,
                                heads=cfg.heads,kv_heads=cfg.kv_heads,layers=cfg.layers,
                                vocab=cfg.vocab,prompt_tokens=n,chunk_size=chunk_size,
                                continuation_tokens=continuation_tokens)
    if estimate["workspace_and_kv_estimate_bytes"]>budget:
        raise MemoryError("Segmented estimate exceeds explicit workspace budget")
    memory=memory_preflight(checkpoint,context_tokens=context,capacity_mib=capacity_mib,
                            reserve_mib=reserve_mib,max_tensor_mib=max_tensor_mib,head_rows=head_rows)
    refuse_blocked(memory)
    # Existing preflight includes resident KV. Add segmented extra estimate
    # conservatively even where stack/repeat buffers overlap its estimate.
    if memory["estimated_working_set_bytes"]+estimate["extra_workspace_estimate_bytes"]>memory["available_policy_bytes"]:
        raise MemoryError("Segmented supplemental workspace exceeds memory policy")

    with torch.inference_mode():
        engine=StreamingLlama(checkpoint,device="cpu",max_tensor_mib=max_tensor_mib,head_rows=head_rows)
        x=torch.stack([engine._rows("model.embed_tokens.weight",t,t+1).reshape(cfg.dim) for t in prompt])
        dh=cfg.dim//cfg.heads
        max_scores=0
        for layer in range(cfg.layers):
            prefix=f"model.layers.{layer}."
            w={name:engine._weight(prefix+name) for name in LAYER_NAMES}
            chunks=[]
            for start in range(0,n,chunk_size):
                end=min(n,start+chunk_size)
                c=end-start
                block=x[start:end]
                norm=_rms(block,w["input_layernorm.weight"],cfg.rms_eps)
                q=(norm@w["self_attn.q_proj.weight"].T).reshape(c,cfg.heads,dh).transpose(0,1)
                k=(norm@w["self_attn.k_proj.weight"].T).reshape(c,cfg.kv_heads,dh).transpose(0,1)
                v=(norm@w["self_attn.v_proj.weight"].T).reshape(c,cfg.kv_heads,dh).transpose(0,1)
                # Absolute RoPE positions, not positions reset per segment.
                q=torch.stack([_llama_rope(q[:,j,:],start+j,cfg.rope_theta) for j in range(c)],dim=1)
                k=torch.stack([_llama_rope(k[:,j,:],start+j,cfg.rope_theta) for j in range(c)],dim=1)
                engine.keys[layer].extend(t.clone() for t in k.unbind(dim=1))
                engine.values[layer].extend(t.clone() for t in v.unbind(dim=1))
                keys=torch.stack(engine.keys[layer],dim=1).repeat_interleave(cfg.heads//cfg.kv_heads,dim=0)
                values=torch.stack(engine.values[layer],dim=1).repeat_interleave(cfg.heads//cfg.kv_heads,dim=0)
                scores=q@keys.transpose(-1,-2)/math.sqrt(dh)
                _require(tuple(scores.shape)==(cfg.heads,c,end)
                         and scores.numel()<=estimate["max_attention_score_elements"],
                         "Segment score shape/budget mismatch")
                max_scores=max(max_scores,scores.numel())
                mask=torch.arange(end,device="cpu").unsqueeze(0)>torch.arange(start,end,device="cpu").unsqueeze(1)
                probs=torch.softmax(scores.masked_fill(mask.unsqueeze(0),-float("inf")),dim=-1)
                attended=probs@values
                mix=attended.transpose(0,1).reshape(c,cfg.dim)
                y=block+mix@w["self_attn.o_proj.weight"].T
                mlp=_rms(y,w["post_attention_layernorm.weight"],cfg.rms_eps)
                y=y+(F.silu(mlp@w["mlp.gate_proj.weight"].T)*
                     (mlp@w["mlp.up_proj.weight"].T))@w["mlp.down_proj.weight"].T
                chunks.append(y)
                del norm,q,k,v,keys,values,scores,mask,probs,attended,mix,mlp,y,block
            x=torch.cat(chunks,dim=0)
            del chunks,w
        head_input=_rms(x,engine._final_norm,cfg.rms_eps)
        head_name="model.embed_tokens.weight" if cfg.tied_head else "lm_head.weight"
        logits=torch.cat([head_input@engine._rows(head_name,start,min(cfg.vocab,start+head_rows)).T
                          for start in range(0,cfg.vocab,head_rows)],dim=1)
        _require(tuple(logits.shape)==(n,cfg.vocab) and torch.isfinite(logits).all().item(),
                 "Nonfinite or incomplete fixture logits")
        for keys,values in zip(engine.keys,engine.values):
            _require(len(keys)==len(values)==n and
                     all(tuple(k.shape)==(cfg.kv_heads,dh) and torch.isfinite(k).all().item() for k in keys)
                     and all(tuple(v.shape)==(cfg.kv_heads,dh) and torch.isfinite(v).all().item() for v in values),
                     "Nonfinite or incomplete fixture KV")
        engine.position=n
        engine._sync()
    return FixtureContinuation(engine,n,continuation_tokens),logits,{"schema":RECEIPT,"status":"UNVERIFIED_TINY_CPU_SEGMENTED_FIXTURE",
                         "model_source":"caller-declared-synthetic-tiny-layout",
                         "prompt_tokens":n,"chunk_size":chunk_size,
                         "continuation_tokens_authorized":continuation_tokens,
                         "continuation_context_cap":context,
                         "continuation_scope":"bounded-tiny-fixture-api",
                         "absolute_positions_preserved":True,
                         "max_attention_score_elements_observed":max_scores,
                         "workspace":estimate,"memory_policy":memory,
                         "default_single_or_batched_modified":False,
                         "reference_parity_verified":False,"field_acceptance":"HELD_FIELD",
                         "physical_performance_measured":False,"production_promoted":False,
                         "authority":"NONE","rtol":RTOL,"atol":ATOL}
