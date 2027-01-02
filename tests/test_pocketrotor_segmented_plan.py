import unittest
from threading import Event,Thread
from scripts.pocketrotor_chunked_prefill import workspace_estimate,field_plan,approved_chunked_fixture,FixtureContinuation


def layout():
    return dict(hidden=8,intermediate=16,heads=2,kv_heads=1,layers=2,vocab=32)


class SegmentedPlanTests(unittest.TestCase):
    def test_long_field_targets_and_continuation_context(self):
        p=field_plan(checkpoint_sha256="a"*64,runtime_source_sha256="b"*64,
                     reference_sha256="c"*64,max_context=2078,workspace_budget_bytes=2**30,**layout())
        self.assertEqual([r["estimate"]["required_context_tokens"] for r in p["cases"]],[159,543,2079])
        self.assertIn("CHECKPOINT_CONTEXT_LIMIT",p["cases"][-1]["blocking_limits"])
        for r in p["cases"]:
            self.assertEqual(r["status"],"HELD_FIELD")
            self.assertLess(r["estimate"]["max_attention_score_elements"],
                            2*r["estimate"]["prompt_tokens"]**2)
        self.assertFalse(p["model_execution"])
        self.assertEqual(p["authority"],"NONE")
        low=field_plan(checkpoint_sha256="a"*64,runtime_source_sha256="b"*64,
                       reference_sha256="c"*64,max_context=2079,workspace_budget_bytes=1,**layout())
        self.assertTrue(all("WORKSPACE_POLICY_LIMIT" in r["blocking_limits"] for r in low["cases"]))
        with self.assertRaises(ValueError):
            field_plan(checkpoint_sha256="a"*64,runtime_source_sha256="b"*64,
                       reference_sha256="0"*64,max_context=2079,workspace_budget_bytes=1,**layout())
    def test_estimated_bytes_separate_kv_workspace_and_refusal(self):
        a=workspace_estimate(**layout(),prompt_tokens=17,chunk_size=4,continuation_tokens=3)
        self.assertEqual(a["max_attention_score_elements"],2*4*17)
        self.assertEqual(a["retained_kv_fp32_estimate_bytes"],4*2*2*20*1*4)
        self.assertEqual(a["workspace_and_kv_estimate_bytes"],a["extra_workspace_estimate_bytes"]+
                         a["retained_kv_fp32_estimate_bytes"])
        self.assertFalse(a["hard_allocator_bound"])
        for n,c in ((0,1),(2049,1),(17,0),(17,25),(17,True)):
            with self.assertRaises(ValueError):workspace_estimate(**layout(),prompt_tokens=n,chunk_size=c)
        bad=layout();bad["heads"]=3
        with self.assertRaises(ValueError):workspace_estimate(**bad,prompt_tokens=17,chunk_size=4)
    def test_continuation_cap_api_guard(self):
        class FakeEngine:
            position=3
            def __init__(self): self.calls=[]
            def step(self,token): self.calls.append(token);self.position+=1;return token
        for k in (0,1,3):
            engine=FakeEngine();facade=FixtureContinuation(engine,3,k)
            for token in range(k):self.assertEqual(facade.step(token),token)
            with self.assertRaisesRegex(ValueError,"continuation cap"):facade.step(99)
            self.assertEqual(len(engine.calls),k)
            self.assertEqual(facade.remaining,0)
            self.assertEqual(facade.position,3+k)
    def test_continuation_internal_failure_invalidates(self):
        class FailedEngine:
            position=3
            calls=0
            def step(self,token): self.calls+=1;self.position+=1;raise ValueError("fixture failure")
        e=FailedEngine();f=FixtureContinuation(e,3,2)
        with self.assertRaisesRegex(ValueError,"fixture failure"):f.step(1)
        with self.assertRaisesRegex(RuntimeError,"invalidated"):f.step(2)
        self.assertEqual(e.calls,1)
        with self.assertRaises(ValueError):FixtureContinuation(e,3,32)
    def test_concurrent_steps_busy_before_dispatch_and_exact_cap(self):
        entered,release=Event(),Event()
        class BlockingEngine:
            position=3
            def __init__(self):self.calls=[]
            def step(self,token):
                self.calls.append(token);entered.set()
                if not release.wait(5):raise RuntimeError("test synchronization timeout")
                self.position+=1;return token
        engine=BlockingEngine();facade=FixtureContinuation(engine,3,1)
        got=[];errors=[]
        def work():
            try:got.append(facade.step(1))
            except BaseException as exc:errors.append(exc)
        t=Thread(target=work);t.start()
        try:
            self.assertTrue(entered.wait(5))
            with self.assertRaisesRegex(RuntimeError,"BUSY"):facade.step(2)
            with self.assertRaisesRegex(RuntimeError,"BUSY"):facade.kv_snapshot(max_copy_bytes=100)
            with self.assertRaisesRegex(RuntimeError,"BUSY"):_=facade.position
            with self.assertRaisesRegex(RuntimeError,"BUSY"):_=facade.remaining
            self.assertEqual(engine.calls,[1])
        finally:
            release.set();t.join(5)
        self.assertFalse(t.is_alive());self.assertEqual(errors,[]);self.assertEqual(got,[1])
        self.assertEqual(facade.position,4);self.assertEqual(facade.remaining,0)
        with self.assertRaisesRegex(ValueError,"continuation cap"):facade.step(2)
        self.assertEqual(engine.calls,[1])
    def test_concurrent_snapshot_and_step_busy_no_partial_state(self):
        entered,release=Event(),Event()
        class FakeTensor:
            def numel(self):return 1
            def element_size(self):return 4
            def clone(self):
                entered.set()
                if not release.wait(5):raise RuntimeError("test synchronization timeout")
                return object()
        class FakeEngine:
            position=1
            def __init__(self):self.keys=[[FakeTensor()]];self.values=[[FakeTensor()]];self.calls=[]
            def step(self,token):self.calls.append(token);self.position+=1;return token
        engine=FakeEngine();facade=FixtureContinuation(engine,1,1)
        got=[];errors=[]
        def work():
            try:got.append(facade.kv_snapshot(max_copy_bytes=8))
            except BaseException as exc:errors.append(exc)
        t=Thread(target=work);t.start()
        try:
            self.assertTrue(entered.wait(5))
            with self.assertRaisesRegex(RuntimeError,"BUSY"):facade.step(9)
            with self.assertRaisesRegex(RuntimeError,"BUSY"):facade.kv_snapshot(max_copy_bytes=8)
            self.assertEqual(engine.calls,[])
        finally:
            release.set();t.join(5)
        self.assertFalse(t.is_alive());self.assertEqual(errors,[]);self.assertEqual(len(got),1)
        self.assertEqual(facade.position,1);self.assertEqual(facade.remaining,1)
        self.assertEqual(facade.step(4),4)
        self.assertEqual(engine.calls,[4])
        self.assertEqual(facade.remaining,0)
    def test_refuse_before_any_runtime_import(self):
        with self.assertRaises(PermissionError):
            approved_chunked_fixture(None,[1],chunk_size=1,workspace_budget_bytes=1)
        for prompt,device in (([1],"cuda"),([],"cpu"),([True],"cpu"),([1]*65,"cpu")):
            with self.assertRaises(ValueError):
                approved_chunked_fixture(None,prompt,chunk_size=1,workspace_budget_bytes=1,
                                          approve_fixture=True,device=device)


if __name__=="__main__":
    unittest.main()
