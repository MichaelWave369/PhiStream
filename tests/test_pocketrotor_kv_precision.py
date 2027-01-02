from dataclasses import replace
from hashlib import sha256
import json
import math
import struct
import unittest
from unittest.mock import patch

from scripts.pocketrotor_kv_precision import (
    freeze_contract,begin,append,state_sha256,read_record,review_record_source,
    review_fixture_logits,KVRecord,KVFixtureState)
from scripts.pocketrotor_routed_parity import plan_sha256


def pack(values):return struct.pack(f"<{len(values)}f",*values)
def unpack(raw):return struct.unpack(f"<{len(raw)//4}f",raw)
def digest(raw):return sha256(raw).hexdigest()


def contract(profile="Q4",recent=2,**changes):
    params=dict(checkpoint_sha256="a"*64,profile=profile,layers=2,kv_heads=2,head_dim=4,
                max_context=8,recent_tokens=recent,retained_budget_bytes=100000,
                workspace_budget_bytes=100000)
    params.update(changes)
    return freeze_contract(**params)


def token(pos,layers=2):
    return [{"key_fp32":pack([((pos+1)*(.021+i*.017)+layer*.03) for i in range(8)]),
             "value_fp32":pack([((pos+1)*(.07-i*.011)+layer*.02) for i in range(8)])}
            for layer in range(layers)]


def state(c,count):
    result=begin(c,plan_sha256(c))
    for pos in range(count):
        result,_=append(result,state_sha256(result),position=pos,layers=token(pos,c["layers"]))
    return result


def read(s,pos,layer,role):
    return read_record(s,state_sha256(s),position=pos,layer=layer,role=role,decode_budget_bytes=32)


def attention_logits(keys,values,query):
    # Independent tiny 2-head dot-product attention and fixed fixture projection.
    out=[]
    for head in range(2):
        q=query[head*4:(head+1)*4]
        k=[row[head*4:(head+1)*4] for row in keys]
        v=[row[head*4:(head+1)*4] for row in values]
        scores=[sum(a*b for a,b in zip(q,vec))/2 for vec in k]
        exp=[math.exp(s-max(scores)) for s in scores]
        total=sum(exp)
        out.extend(sum(w*row[i] for w,row in zip(exp,v))/total for i in range(4))
    # This is deliberately not a model vocabulary head.
    return pack([out[0]+out[4],out[2]-out[6],-out[3]-out[7]])


class KVPrecisionTests(unittest.TestCase):
    def test_malformed_contract_refused_before_serialization(self):
        c=contract();expected=plan_sha256(c)
        bogus=dict(c);bogus["x"*100000]=bogus.pop("schema")
        bad=[bogus,{str(i):i for i in range(1000)},dict(c,layers=1<<50000),dict(c,workspace_budget_bytes=1<<50000),
             dict(c,logit_atol=1<<50000),dict(c,greedy_parity_required=1),
             dict(c,checkpoint_sha256_declared="a"*100000),dict(c,profile="x"*100000)]
        with patch("scripts.pocketrotor_kv_precision._json",side_effect=AssertionError("must not serialize")):
            for malformed in bad:
                with self.assertRaises(ValueError):begin(malformed,expected)
    def test_growth_recent_policy_source_chain_and_exact_retention(self):
        c=contract()
        s=begin(c,plan_sha256(c));history=[s]
        for pos in range(5):
            s,receipt=append(s,state_sha256(s),position=pos,layers=token(pos))
            history.append(s)
            self.assertEqual(receipt["positions"],pos+1)
            self.assertEqual(receipt["retained_payload_bytes"],sum(len(r.payload) for r in s.records))
            self.assertEqual(receipt["canonical_metadata_overhead_bytes"],
                             len(s.contract)+sum(len(r.metadata) for r in s.records))
            self.assertEqual(receipt["logical_retained_total_bytes"],
                             receipt["retained_payload_bytes"]+receipt["canonical_metadata_overhead_bytes"])
            self.assertLessEqual(receipt["logical_retained_total_bytes"],c["retained_budget_bytes"])
            self.assertFalse(receipt["global_allocator_bound"])
        for pos in range(5):
            for layer in range(2):
                for role in ("key","value"):
                    _,m=read(s,pos,layer,role)
                    self.assertEqual(m["precision"],"Q4" if pos<3 else "FP16")
                    raw=token(pos)[layer][role+"_fp32"]
                    self.assertEqual(m["logical_source_fp32_sha256"],digest(raw))
                    r=review_record_source(s,state_sha256(s),position=pos,layer=layer,
                                           role=role,original_fp32=raw,decode_budget_bytes=32)
                    self.assertEqual(r["status"],"SUPPLIED_SYNTHETIC_SOURCE_CHAIN_CORRESPONDENCE")
                    self.assertFalse(r["quality_verified"])
                    self.assertEqual(r["field_acceptance"],"HELD_FIELD")
                    if pos<3:
                        self.assertEqual(r["encoding_origin"],"DEMOTED_RETAINED_FP16")
                        self.assertNotEqual(r["encoding_input_sha256"],r["source_sha256"])
        # Old state untouched, new records may share immutable bytes only.
        self.assertEqual(read(history[2],0,0,"key")[1]["precision"],"FP16")
        self.assertEqual(len(history[0].records),0)
        self.assertEqual(state_sha256(s),state_sha256(state(c,5)))
    def test_profiles_realized_bytes_and_independent_attention_logits(self):
        originals=[token(i)[0] for i in range(5)]
        q=[.1,-.2,.3,.4,.1,.2,.3,.4]
        ref=attention_logits([unpack(r["key_fp32"]) for r in originals],
                             [unpack(r["value_fp32"]) for r in originals],q)
        receipts={}
        for p,recent in (("FP32",0),("FP16",0),("Q8",2),("Q4",2)):
            with self.subTest(profile=p):
                c=contract(p,recent);s=state(c,5)
                keys=[read(s,i,0,"key")[0] for i in range(5)]
                vals=[read(s,i,0,"value")[0] for i in range(5)]
                if p=="FP32":
                    self.assertEqual(keys,[r["key_fp32"] for r in originals])
                if p=="FP16":
                    self.assertEqual(keys,[pack(struct.unpack("<8e",struct.pack("<8e",*unpack(r["key_fp32"])))) for r in originals])
                actual=attention_logits([unpack(k) for k in keys],[unpack(v) for v in vals],q)
                review=review_fixture_logits(s,state_sha256(s),reference_fp32=ref,candidate_fp32=actual)
                self.assertEqual(review["status"],"WITHIN_FIXTURE_TOLERANCE")
                self.assertTrue(review["greedy_equal"])
                self.assertFalse(review["model_quality_verified"])
                receipts[p]=review["max_abs_logit_error"]
        self.assertEqual(receipts["FP32"],0)
        self.assertGreater(receipts["Q4"],0)
        self.assertGreater(receipts["Q8"],0)
    def test_known_q4_nibble_zero_and_q8_direct(self):
        for p,raw,expected in (
            ("Q4",pack([-7.,0.,7.,-1.]*2),struct.pack("<f",1.)+bytes([0x70,0x6e])+struct.pack("<f",1.)+bytes([0x70,0x6e])),
            ("Q8",pack([-127.,0.,127.,-1.]*2),struct.pack("<f4b",1.,-127,0,127,-1)*2),
        ):
            c=contract(p,0)
            s=begin(c,plan_sha256(c))
            s,_=append(s,state_sha256(s),position=0,layers=[{"key_fp32":raw,"value_fp32":bytes(32)}]*2)
            self.assertEqual(s.records[0].payload,expected)
            self.assertEqual(read(s,0,0,"key")[0],raw)
            self.assertEqual(read(s,0,0,"value")[0],bytes(32))
            self.assertEqual(read(s,0,0,"key")[1]["encoding_origin"],"INITIAL_FP32")
    def test_retained_transient_and_decode_budget_refusal_before_encode(self):
        for changes in ({"retained_budget_bytes":1000},{"workspace_budget_bytes":5000}):
            c=contract(**changes);s=begin(c,plan_sha256(c));before=state_sha256(s)
            with patch("scripts.pocketrotor_kv_precision._encode",side_effect=AssertionError("no encode")):
                with self.assertRaises(MemoryError):
                    append(s,before,position=0,layers=token(0))
            self.assertEqual(state_sha256(s),before)
            self.assertEqual(s.records,())
        s=state(contract(),1)
        with patch("scripts.pocketrotor_kv_precision._decode",side_effect=AssertionError("no decode")):
            with self.assertRaises(MemoryError):
                read_record(s,state_sha256(s),position=0,layer=0,role="key",decode_budget_bytes=31)
    def test_shape_position_context_state_and_provenance_refusals(self):
        c=contract(max_context=2);s=state(c,1)
        for pos,layers in ((0,token(1)),(2,token(1)),(True,token(1)),(1,token(1)[:1]),
                           (1,[{"key_fp32":bytes(31),"value_fp32":bytes(32)}]*2),
                           (1,[{"key_fp32":bytearray(32),"value_fp32":bytes(32)}]*2)):
            with self.assertRaises(ValueError):append(s,state_sha256(s),position=pos,layers=layers)
        with self.assertRaises(ValueError):append(s,"b"*64,position=1,layers=token(1))
        full=state(c,2)
        with self.assertRaises(ValueError):append(full,state_sha256(full),position=2,layers=token(2))
        with self.assertRaises(ValueError):review_record_source(s,state_sha256(s),position=0,layer=0,
                                        role="key",original_fp32=bytes(32),decode_budget_bytes=32)
        rec=s.records[0];m=json.loads(rec.metadata);m["layer"]=1
        bad=KVFixtureState(s.contract,(KVRecord(json.dumps(m,sort_keys=True,separators=(",",":")).encode(),rec.payload),)+s.records[1:])
        with self.assertRaises(ValueError):read(bad,0,0,"key")
        bad=replace(s,records=s.records[:-1])
        with self.assertRaises(ValueError):read(bad,0,0,"key")
    def test_nonfinite_unsupported_precision_and_mutated_quantized_bytes(self):
        for k,v in (("profile","Q2"),("head_dim",3),("kv_heads",True),("recent_tokens",17)):
            with self.assertRaises(ValueError):contract(**{k:v})
        s=begin(contract(),plan_sha256(contract()))
        for raw in (pack([float("nan")]*8),pack([float("inf")]*8),pack([1e10]*8)):
            bad=token(0);bad[0]["key_fp32"]=raw
            with self.assertRaises(ValueError):append(s,state_sha256(s),position=0,layers=bad)
        for p in ("Q4","Q8"):
            s=state(contract(p,0),1);rec=s.records[0]
            payload=bytearray(rec.payload);payload[4]=255 if p=="Q4" else 128
            m=json.loads(rec.metadata);m["payload_sha256"]=digest(payload)
            bad=replace(s,records=(KVRecord(json.dumps(m,sort_keys=True,separators=(",",":")).encode(),bytes(payload)),)+s.records[1:])
            with self.assertRaises(ValueError):read(bad,0,0,"key")
    def test_actual_q4_fixture_tolerance_and_greedy_loss(self):
        # One-token attention returns V itself; the fixed projection makes
        # coarse quantization visibly lose both precision and an in-bound tie.
        for raw,within,greedy in (([.49,7.,.51,0.,0.,7.,0.,0.],False,True),
                                  ([.041,.7,.049,0.,0.,.7,0.,0.],True,False)):
            c=contract("Q4",0);s=begin(c,plan_sha256(c));q=[.1]*8
            key=pack([.2]*8);value=pack(raw)
            s,_=append(s,state_sha256(s),position=0,layers=[{"key_fp32":key,"value_fp32":value}]*2)
            ref=attention_logits([unpack(key)],[unpack(value)],q)
            actual=attention_logits([unpack(read(s,0,0,"key")[0])],[unpack(read(s,0,0,"value")[0])],q)
            result=review_fixture_logits(s,state_sha256(s),reference_fp32=ref,candidate_fp32=actual)
            self.assertEqual(result["status"],"QUALITY_REGRESSION_HELD")
            self.assertEqual(result["within_logit_tolerance"],within)
            self.assertEqual(result["greedy_equal"],greedy)
    def test_chunk_grouping_and_quality_negatives_preserved(self):
        c=contract("Q8",2);a=state(c,6)
        b=begin(c,plan_sha256(c))
        for first,last in ((0,1),(1,4),(4,6)):
            for pos in range(first,last):b,_=append(b,state_sha256(b),position=pos,layers=token(pos))
        self.assertEqual(state_sha256(a),state_sha256(b))
        negative=review_fixture_logits(a,state_sha256(a),reference_fp32=pack([1.,0.]),candidate_fp32=pack([.7,0.]))
        self.assertEqual(negative["status"],"QUALITY_REGRESSION_HELD")
        self.assertFalse(negative["within_logit_tolerance"])
        greedy=review_fixture_logits(a,state_sha256(a),reference_fp32=pack([1.,.99]),candidate_fp32=pack([.99,1.]))
        self.assertEqual(greedy["status"],"QUALITY_REGRESSION_HELD")
        self.assertTrue(greedy["within_logit_tolerance"])
        self.assertFalse(greedy["greedy_equal"])


if __name__=="__main__":
    unittest.main()
