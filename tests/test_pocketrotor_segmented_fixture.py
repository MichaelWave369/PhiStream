import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from phistream.safeweights import LocalCheckpoint
from phistream.llama import StreamingLlama
from phistream.prefill import MAX_BATCH_PREFILL_TOKENS
from scripts.pocketrotor_chunked_prefill import approved_chunked_fixture
from test_llama_execution import local_llama,independent_batched_logits


class SegmentedFixtureTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)
        self.conf,self.weights=local_llama(self.path)
        self.ckpt=LocalCheckpoint(self.path)
    def execute(self,ids,chunk,ckpt=None,**kwargs):
        params=dict(chunk_size=chunk,workspace_budget_bytes=1024**2,continuation_tokens=3,
                    capacity_mib=16,reserve_mib=1,max_tensor_mib=1,head_rows=7,
                    approve_fixture=True)
        params.update(kwargs)
        return approved_chunked_fixture(ckpt or self.ckpt,list(ids),**params)
    def check_kv(self,candidate,serial):
        keys, values=candidate.kv_snapshot(max_copy_bytes=1024**2)
        self.assertEqual(len(keys),len(serial.keys));self.assertEqual(len(values),len(serial.values))
        for actual,expected in [(keys,serial.keys),(values,serial.values)]:
            for row_a,row_b in zip(actual,expected):
                self.assertEqual(len(row_a),len(row_b))
                for x,y in zip(row_a,row_b):torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-5)
    def test_all_prompt_logits_greedy_and_kv_suffix_match(self):
        before=(self.path/"model.safetensors").read_bytes()
        for ids,chunk in (([1],1),([1,7,5,3,2],1),([1,7,5,3,2],5),
                          ([1,7,5,3,2],2),(list(range(30)),7)):
            with self.subTest(n=len(ids),chunk=chunk):
                serial=StreamingLlama(self.ckpt,device="cpu",max_tensor_mib=1,head_rows=7)
                s=torch.stack([serial.step(t) for t in ids])
                candidate,logits,r=self.execute(ids,chunk)
                oracle=independent_batched_logits(self.weights,self.conf,ids)
                torch.testing.assert_close(logits,s,atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(logits,oracle,atol=1e-5,rtol=1e-5)
                self.assertEqual(logits.argmax(-1).tolist(),oracle.argmax(-1).tolist())
                self.check_kv(candidate,serial)
                self.assertEqual(candidate.position,len(ids))
                self.assertLessEqual(r["max_attention_score_elements_observed"],
                                     2*min(chunk,len(ids))*len(ids))
                self.assertEqual(r["field_acceptance"],"HELD_FIELD")
                # Greedy continuation uses unchanged SINGLE step(), and a
                # fully independent whole-sequence reference for each suffix.
                sequence=list(ids)
                token=int(oracle[-1].argmax())
                for _ in range(3):
                    sequence.append(token)
                    ref=independent_batched_logits(self.weights,self.conf,sequence)[-1]
                    ca=candidate.step(token);sa=serial.step(token)
                    torch.testing.assert_close(ca,sa,atol=1e-5,rtol=1e-5)
                    torch.testing.assert_close(ca,ref,atol=1e-5,rtol=1e-5)
                    self.assertEqual(int(ca.argmax()),int(sa.argmax()))
                    self.assertEqual(int(ca.argmax()),int(ref.argmax()))
                    self.check_kv(candidate,serial)
                    token=int(ref.argmax())
                self.assertEqual(candidate.remaining,0)
                old_position=candidate.position
                with patch.object(StreamingLlama,"_weight",side_effect=AssertionError("no weight read")), \
                     patch.object(StreamingLlama,"_rows",side_effect=AssertionError("no embedding read")):
                    with self.assertRaisesRegex(ValueError,"continuation cap"):
                        candidate.step(token)
                self.assertEqual(candidate.position,old_position)
                self.check_kv(candidate,serial)
        self.assertEqual(MAX_BATCH_PREFILL_TOKENS,24)
        self.assertEqual((self.path/"model.safetensors").read_bytes(),before)
    def test_future_tokens_not_visible_across_or_within_segment(self):
        a,log_a,_=self.execute([1,2,3,4,5],3)
        b,log_b,_=self.execute([1,2,9,13,5],3)
        torch.testing.assert_close(log_a[:2],log_b[:2],atol=1e-5,rtol=1e-5)
        ka,_=a.kv_snapshot(max_copy_bytes=1024**2)
        kb,_=b.kv_snapshot(max_copy_bytes=1024**2)
        for aa,bb in zip(ka,kb):
            for i in (0,1):torch.testing.assert_close(aa[i],bb[i],atol=1e-6,rtol=1e-6)
    def test_zero_continuation_and_snapshot_budget_no_alias(self):
        candidate,_,r=self.execute([1,2,3],2,continuation_tokens=0)
        self.assertEqual(r["continuation_context_cap"],3)
        self.assertEqual(candidate.remaining,0)
        with patch.object(StreamingLlama,"_weight",side_effect=AssertionError("no reads")), \
             patch.object(StreamingLlama,"_rows",side_effect=AssertionError("no reads")):
            with self.assertRaisesRegex(ValueError,"continuation cap"):candidate.step(4)
        self.assertEqual(candidate.position,3)
        with self.assertRaises(MemoryError):candidate.kv_snapshot(max_copy_bytes=1)
        old,_=candidate.kv_snapshot(max_copy_bytes=1024**2)
        old[0][0].fill_(999.)
        current,_=candidate.kv_snapshot(max_copy_bytes=1024**2)
        self.assertFalse(torch.equal(old[0][0],current[0][0]))
    def test_tied_bfloat16_fixture(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg,w=local_llama(Path(folder),dtype="BF16",tied=True)
            ids=[1,8,9,2,12]
            _,logits,_=self.execute(ids,2,LocalCheckpoint(folder))
            torch.testing.assert_close(logits,independent_batched_logits(w,cfg,ids),atol=1e-5,rtol=1e-5)
    def test_invalid_limits_before_engine(self):
        with patch("phistream.llama.StreamingLlama",side_effect=AssertionError("no engine")):
            for ids,chunk,kwargs,exc in (
                ([1],1,{"workspace_budget_bytes":1},MemoryError),
                ([1,2],1,{"capacity_mib":0.001,"reserve_mib":0},MemoryError),
                ([32],1,{},ValueError),([1]*64,1,{},ValueError),
                ([1],25,{},ValueError),([1],1,{"device":"cuda"},ValueError),
            ):
                with self.subTest(ids=len(ids),chunk=chunk),self.assertRaises(exc):
                    self.execute(ids,chunk,**kwargs)


if __name__=="__main__":
    unittest.main()
