from copy import deepcopy
from hashlib import sha256
import math
import struct
import unittest
from unittest.mock import patch

from scripts.pocketrotor_q8s32 import (
    encode_pocket, decode_pocket, review_against_source, FORMAT, BLOCK_BYTES, MAX_BLOB_BYTES)
from scripts.pocketrotor_routed_parity import plan_sha256


def args(shape=[1,32],offset=0):
    return dict(checkpoint_sha256="a"*64,tensor="gate_up",expert_id=2,shape=list(shape),
                offset=offset,storage_budget=65536,execution_budget=262144)


def encode(values,**kw):
    return encode_pocket(struct.pack(f"<{len(values)}f",*values),**(args()|kw))


class Q8S32Tests(unittest.TestCase):
    def test_exact_known_signed_vectors_and_ties(self):
        source=[-127.,-64.,0.,1.,127.]+[0.]*27
        payload,d=encode(source)
        expected=struct.pack("<f32b",1.0,-127,-64,0,1,127,*([0]*27))
        self.assertEqual(payload,expected)
        self.assertEqual(d["format"],FORMAT)
        out,r=decode_pocket(payload,d,plan_sha256(d),execution_budget=128)
        self.assertEqual(struct.unpack("<32f",out),tuple(source))
        self.assertEqual((r["selected_storage_payload_bytes"],r["execution_fp32_bytes"]),(36,128))
        self.assertFalse(r["source_digest_verified_against_supplied_bytes"])
        self.assertEqual(r["authority"],"NONE")
        ties=[63.5,.25,.75,-.25,-.75]+[0.]*27
        p,d=encode(ties)
        self.assertEqual(struct.unpack("<f32b",p)[:6],(.5,127,0,2,0,-2))
        self.assertEqual(encode(ties),(p,d))
    def test_multiple_rows_and_source_review_quantization_error(self):
        values=[i/17 for i in range(-16,16)]+[i*3.25 for i in range(-16,16)]
        raw=struct.pack("<64f",*values)
        payload,d=encode_pocket(raw,**args([2,32]))
        self.assertEqual((len(payload),d["execution_bytes"]),(72,256))
        decoded,_=decode_pocket(payload,d,plan_sha256(d),execution_budget=256)
        # Independent struct/multiply oracle uses format, not candidate decoder.
        expected=[]
        for offset in range(0,len(payload),36):
            scale,*q=struct.unpack_from("<f32b",payload,offset)
            expected.extend(scale*v for v in q)
        oracle=struct.pack("<64f",*expected)
        self.assertEqual(decoded,oracle)
        review=review_against_source(payload,d,plan_sha256(d),original_fp32=raw,execution_budget=256)
        self.assertTrue(review["source_digest_verified_against_supplied_bytes"])
        self.assertGreater(review["max_abs_element_error"],0)
        self.assertLessEqual(review["max_abs_element_error"],review["max_element_error_bound"])
        self.assertEqual(review["field_acceptance"],"HELD_FIELD")
        self.assertFalse(review["source_authentication_verified"])
        with self.assertRaisesRegex(ValueError,"source SHA256 mismatch"):
            review_against_source(payload,d,plan_sha256(d),original_fp32=bytes(256),execution_budget=256)
    def test_selected_range_only_and_corruption(self):
        payload,d=encode([1.]*32,offset=BLOCK_BYTES)
        blob=bytes(BLOCK_BYTES)+payload
        out,r=decode_pocket(blob,d,plan_sha256(d),execution_budget=128)
        altered=bytes([255])*BLOCK_BYTES+payload
        self.assertEqual(decode_pocket(altered,d,plan_sha256(d),execution_budget=128)[0],out)
        self.assertFalse(r["whole_blob_hash_verified"])
        with self.assertRaisesRegex(ValueError,"payload SHA256"):
            decode_pocket(blob[:-1]+bytes([payload[-1]^1]),d,plan_sha256(d),execution_budget=128)
        with self.assertRaises(ValueError):
            decode_pocket(payload,d,plan_sha256(d),execution_budget=128)
    def test_canonical_zero_and_invalid_scale_code_even_if_rehashed(self):
        payload,d=encode([0.]*32)
        self.assertEqual(payload,bytes(36))
        self.assertEqual(decode_pocket(payload,d,plan_sha256(d),execution_budget=128)[0],bytes(128))
        for scale,codes in ((math.nan,[0]*32),(math.inf,[127]+[0]*31),
                            (-0.,[0]*32),(-1.,[127]+[0]*31),
                            (0.,[1]+[0]*31),(1.,[-128]+[0]*31),
                            (1.,[126]+[0]*31),(3.4e38,[127]+[0]*31)):
            with self.subTest(scale=scale,code=codes[0]):
                invalid=struct.pack("<f32b",scale,*codes);mut=deepcopy(d)
                mut["payload_sha256"]=sha256(invalid).hexdigest()
                with self.assertRaises(ValueError):
                    decode_pocket(invalid,mut,plan_sha256(mut),execution_budget=128)
    def test_descriptor_and_budget_mutations(self):
        payload,d=encode([1.]*32)
        for key,value in (("schema","bad"),("format","GGUF"),("model_family","qwen"),
                          ("tensor","unknown"),("expert_id",True),("shape",[1,31]),
                          ("shape",[True,32]),("shape",[256,257]),("shape",[1,10**100]),
                          ("offset",1),("offset",MAX_BLOB_BYTES),
                          ("source_dtype","F16"),("execution_dtype","F64"),
                          ("storage_bytes",35),("execution_bytes",True),("source_bytes",0),
                          ("decoded_fp32_sha256","b"*64),("logical_source_fp32_sha256","0"*64)):
            with self.subTest(key=key):
                changed=dict(d,**{key:value})
                with self.assertRaises(ValueError):
                    decode_pocket(payload,changed,plan_sha256(changed),execution_budget=128)
        with self.assertRaises(ValueError):decode_pocket(payload,d,"b"*64,execution_budget=128)
        with self.assertRaises(MemoryError):decode_pocket(payload,d,plan_sha256(d),execution_budget=127)
        with self.assertRaises(ValueError):decode_pocket(bytearray(payload),d,plan_sha256(d),execution_budget=128)
        with self.assertRaises(ValueError):decode_pocket(payload+b"x",d,plan_sha256(d),execution_budget=128)
    def test_source_precision_and_caps_refuse_not_fallback(self):
        for values in ([float("nan")]+[0.]*31,[float("inf")]+[0.]*31,[2**-149]+[0.]*31):
            with self.assertRaises(ValueError):encode(values)
        with self.assertRaises(ValueError):encode([1.]*31)
        for key,value in (("storage_budget",35),("execution_budget",127)):
            with self.assertRaises(MemoryError):encode([1.]*32,**{key:value})
        with self.assertRaises(ValueError):
            encode_pocket(bytearray(128),**args())
    def test_frozen_descriptor_snapshot_and_exact_maximum(self):
        payload,d=encode([1.]*32)
        digest=plan_sha256(d)
        def mutate_after_snapshot(snapshot):
            actual=plan_sha256(snapshot)
            d["offset"]=36;d["shape"][0]=2
            return actual
        with patch("scripts.pocketrotor_q8s32.plan_sha256",side_effect=mutate_after_snapshot):
            result,_=decode_pocket(payload,d,digest,execution_budget=128)
        self.assertEqual(struct.unpack("<32f",result),(1.,)*32)
        raw=bytes(256*256*4)
        payload,d=encode_pocket(raw,**(args([256,256])|{"storage_budget":73728}))
        self.assertEqual((len(payload),d["execution_bytes"]),(73728,262144))
        result,_=decode_pocket(payload,d,plan_sha256(d),execution_budget=262144)
        self.assertEqual(result,raw)
    def test_forged_self_consistent_payload_can_decode_but_not_source_review(self):
        original=struct.pack("<32f",*([1.]*32))
        p,d=encode([1.]*32)
        other,od=encode([2.]*32)
        changed=dict(d,payload_sha256=od["payload_sha256"],decoded_fp32_sha256=od["decoded_fp32_sha256"])
        _,receipt=decode_pocket(other,changed,plan_sha256(changed),execution_budget=128)
        self.assertFalse(receipt["source_digest_verified_against_supplied_bytes"])
        with self.assertRaisesRegex(ValueError,"deterministic source encoding"):
            review_against_source(other,changed,plan_sha256(changed),original_fp32=original,execution_budget=128)


if __name__=="__main__":
    unittest.main()
