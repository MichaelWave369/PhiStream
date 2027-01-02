"""R10 original pure admission fixture tests; no real source or dispatch."""
import copy
import itertools
import unittest
from scripts import pocketrotor_elastic_bridge as b

MIB=1024*1024
FLOORS={"ram":4096*MIB,"disk":1024*MIB,"vram":2048*MIB}


def head(kind):
    return {"schema":"phistream.elastic-bridge.mock.v1",
            "classification":"SYNTHETIC_FIXTURE","authority":"NONE","kind":kind}


def setup(device="cpu", supported=True, risk="low", task="deep", deadline=5000):
    kinds={"cpu":("ram","disk"),"cuda":("ram","disk","vram")}.get(device,())
    cap={**head("capability"), "supported":supported, "node_sha256":"1"*64,
         "epoch_sha256":"2"*64,"device":device,"model_sha256":"3"*64,
         "backend_sha256":"4"*64,"context_limit":128,"max_output_tokens":32,
         "resource_ids":{k:str(i+5)*64 for i,k in enumerate(kinds)},
         "estimated_bytes":{k:100 for k in kinds}}
    policy={**head("policy"),"policy_version":"elastic-shadow-v1","device":device,
            "reserve_bytes":{k:0 for k in kinds},"max_sample_age_ms":1000}
    req={**head("request"),"request_id":"req-1","consent_ref":"consent-1",
         "room_id":"lab","task_class":task,"risk":risk,
         "capability_sha256":b.capability_sha256(cap),"policy_sha256":b.policy_sha256(policy),
         **{k:cap[k] for k in ("model_sha256","backend_sha256","device","node_sha256",
                              "epoch_sha256")},"input_sha256":"8"*64,
         "prompt_tokens":16,"max_output_tokens":16,"created_ms":100,"deadline_ms":deadline}
    consent={**head("consent"),"reference":"consent-1","subject":"lab",
             "request_sha256":b.request_sha256(req),"issued_ms":105,"expires_ms":2000,
             "decision":"fixture_allow"}
    snapshot={**head("snapshot"),"snapshot_id_sha256":"9"*64,"node_sha256":"1"*64,
              "epoch_sha256":"2"*64,"device":device,"observed_ms":110,
              "contended":False,"resources":[{"kind":k,"resource_sha256":cap["resource_ids"][k],
                  "total_bytes":FLOORS[k]+300,"free_bytes":FLOORS[k]+100} for k in kinds]}
    return cap,policy,req,snapshot,consent


def repin(bundle):
    cap,pol,req,snap,consent=bundle
    req["capability_sha256"]=b.capability_sha256(cap)
    req["policy_sha256"]=b.policy_sha256(pol)
    consent["request_sha256"]=b.request_sha256(req)


class BridgeTests(unittest.TestCase):
    def assert_disconnected(self, result):
        self.assertFalse(result["execution_allowed"])
        self.assertFalse(result["production_authorized"])
        self.assertFalse(result["fallback_allowed"])
        self.assertFalse(result["lease_granted"])
        self.assertTrue(result["default_disconnected"])
        self.assertEqual(result["authority"],"NONE")
        self.assertEqual(result["production_status"],"HELD")

    def decide(self, args, status, reason=None, **kwargs):
        result=b.admit_mock(*args,now_ms=kwargs.pop("now_ms",120),**kwargs)
        self.assertEqual(result["status"],status)
        if reason is not None: self.assertEqual(result["reason"],reason)
        self.assert_disconnected(result)
        self.assertEqual(result["synthetic_feasible"],status=="SHADOW_ONLY")
        return result

    def test_exact_boundary_and_independent_reserve_oracle(self):
        for device in ("cpu","cuda"):
            for selected in range(len(setup(device)[3]["resources"])):
                for policy_delta,demand,total_delta,free_delta in itertools.product(
                        (-1,0,1,200), (1,100,1000), (-1,0,1),(-1,0,1)):
                    args=setup(device)
                    cap,pol,req,snapshot,consent=args
                    row=snapshot["resources"][selected]; kind=row["kind"]
                    pol["reserve_bytes"][kind]=FLOORS[kind]+policy_delta
                    cap["estimated_bytes"][kind]=demand
                    reserve=max(FLOORS[kind],FLOORS[kind]+policy_delta)
                    needed=demand+reserve
                    row["total_bytes"]=needed+total_delta
                    row["free_bytes"]=needed+free_delta
                    repin(args)
                    expected=("HELD" if free_delta>total_delta else
                              "REFUSED" if total_delta<0 else
                              "DEFERRED" if free_delta<0 else "SHADOW_ONLY")
                    result=self.decide(args,expected)
                    if expected!="HELD":
                        account=next(r for r in result["resources"] if r["kind"]==kind)
                        self.assertEqual(account["needed_bytes"],needed)
                        self.assertEqual(account["effective_reserve_bytes"],reserve)

    def test_missing_contradiction_precedence_and_identity(self):
        args=setup("cuda")
        r=args[3]["resources"]
        r[0]["total_bytes"]=0
        r[0]["free_bytes"]=1
        r[1]["free_bytes"]=None
        r.pop()
        result=self.decide(args,"HELD","CONTRADICTORY_RESOURCE_COUNTERS")
        self.assertEqual(result["resources"][0]["total_bytes"],0)
        self.assertEqual(result["resources"][0]["free_bytes"],1)
        args=setup("cuda")
        args[3]["resources"].pop()
        result=self.decide(args,"UNKNOWN","MISSING_RESOURCE_EVIDENCE")
        self.assertEqual(result["resources"][-1]["kind"],"vram")
        self.assertIsNone(result["resources"][-1]["free_bytes"])
        args=setup()
        args[3]["resources"][0]["total_bytes"]=None
        self.decide(args,"UNKNOWN","MISSING_RESOURCE_EVIDENCE")
        args=setup()
        args[3]["resources"][0]["resource_sha256"]="f"*64
        self.decide(args,"HELD","DUPLICATE_OR_WRONG_RESOURCE")
        args=setup()
        args[3]["resources"].append(copy.deepcopy(args[3]["resources"][0]))
        self.decide(args,"HELD","DUPLICATE_OR_WRONG_RESOURCE")
        args=setup()
        args[3]["resources"][0]["resource_sha256"]=args[3]["resources"][1]["resource_sha256"]
        self.decide(args,"HELD","DUPLICATE_OR_WRONG_RESOURCE")
        args=list(setup()); args[3]=None
        self.decide(args,"UNKNOWN","MISSING_SNAPSHOT")

    def test_time_scope_freshness_deadline_and_cancel(self):
        for key,value in (("node_sha256","a"*64),("epoch_sha256","a"*64),("device","cuda")):
            args=setup();args[3][key]=value
            self.decide(args,"HELD","SNAPSHOT_SCOPE_MISMATCH")
        args=setup()
        self.decide(args,"SHADOW_ONLY",now_ms=1110)
        self.decide(args,"HELD","STALE_SNAPSHOT",now_ms=1111)
        args=setup();args[3]["observed_ms"]=121
        self.decide(args,"HELD","SNAPSHOT_TIME_OUTSIDE_REQUEST")
        args=setup();args[3]["observed_ms"]=99
        self.decide(args,"HELD","SNAPSHOT_TIME_OUTSIDE_REQUEST")
        args=setup(deadline=20)
        self.decide(args,"REFUSED","DEADLINE_EXPIRED")
        args=setup(task="reflex",deadline=5000)
        self.decide(args,"REFUSED","DEADLINE_EXPIRED",now_ms=2100)
        self.decide(setup(),"REFUSED","CANCELLED",cancelled=True)
        self.decide(setup(),"HELD","INVALID_FIXTURE_CONTRACT",cancelled=1)
        self.decide(setup(),"HELD","FUTURE_REQUEST",now_ms=99)
        args=setup();args[3]["contended"]=True
        self.decide(args,"DEFERRED","CONTENDED_OR_FREE_CAPACITY_INSUFFICIENT")

    def test_consent_scope_timing_and_deny(self):
        for key,value in (("reference","other"),("request_sha256","a"*64),
                          ("subject","owner"),("source","LIVE"),
                          ("authority","OWNER"),("issued_ms",121),("issued_ms",99),
                          ("expires_ms",120),("expires_ms",600000)):
            args=setup();args[4][key]=value
            self.decide(args,"HELD","INVALID_OR_ABSENT_CONSENT_FIXTURE")
        args=list(setup());args[4]=None
        self.decide(args,"HELD","INVALID_OR_ABSENT_CONSENT_FIXTURE")
        args=setup();args[4]["decision"]="fixture_deny"
        self.decide(args,"REFUSED","CONSENT_FIXTURE_DENIED")
        args=setup();args[2]["input_sha256"]="a"*64
        self.decide(args,"HELD","INVALID_OR_ABSENT_CONSENT_FIXTURE")
        args=setup();args[1]["reserve_bytes"]["disk"]+=1
        self.decide(args,"HELD","INVALID_FIXTURE_CONTRACT")

    def test_unsupported_risk_and_no_fallback(self):
        for device in ("accelerator","distributed","cpu"):
            self.decide(setup(device,supported=False),"UNSUPPORTED",
                        "CAPABILITY_NOT_SUPPORTED")
        args=setup();args[2]["device"]="cuda";repin(args)
        self.decide(args,"UNSUPPORTED","CAPABILITY_NOT_SUPPORTED")
        for key in ("model_sha256","backend_sha256","node_sha256","epoch_sha256"):
            args=setup();args[2][key]="a"*64;repin(args)
            self.decide(args,"HELD","CAPABILITY_SCOPE_MISMATCH")
        for risk in ("review","restricted"):
            self.decide(setup(risk=risk),"HELD","HUMAN_REVIEW_REQUIRED")
        args=setup();args[2]["max_output_tokens"]=33;repin(args)
        self.decide(args,"REFUSED","TOKEN_BUDGET_EXCEEDED")
        args=setup();args[2]["prompt_tokens"]=113;repin(args)
        self.decide(args,"REFUSED","TOKEN_BUDGET_EXCEEDED")

    def test_malformed_bounds_and_schema(self):
        for location,key,value in ((0,"authority","READY"),(0,"schema","v2"),
                (0,"model_sha256","a"*100000),(0,"supported",1),(0,"device","unknown"),
                (1,"max_sample_age_ms",300001),(1,"policy_version","other"),
                (2,"prompt_tokens",True),(2,"created_ms",2**63-1),(2,"deadline_ms",0),
                (2,"room_id","production"),(2,"request_id","a"*100000)):
            args=setup();args[location][key]=value
            self.decide(args,"HELD","INVALID_FIXTURE_CONTRACT")
        args=setup();args[0]["resource_ids"]["disk"]=args[0]["resource_ids"]["ram"]
        self.decide(args,"HELD","INVALID_FIXTURE_CONTRACT")
        args=setup();args[0]["estimated_bytes"]["ram"]=2**51
        self.decide(args,"HELD","INVALID_FIXTURE_CONTRACT")
        for key,value in (("total_bytes",True),("free_bytes",-1),("free_bytes",2**51),
                          ("resource_sha256","a"*100000)):
            args=setup();args[3]["resources"][0][key]=value
            self.decide(args,"HELD","INVALID_SNAPSHOT")
        args=setup();args[3]["resources"]*=4
        self.decide(args,"HELD","INVALID_SNAPSHOT")
        args=setup();args[0]["x"*100000]=1
        self.decide(args,"HELD","INVALID_FIXTURE_CONTRACT")

    def test_result_binding_immutability_and_unknown_precedence(self):
        args=setup()
        first=self.decide(args,"SHADOW_ONLY")
        self.assertEqual(first,self.decide(args,"SHADOW_ONLY"))
        self.assertEqual(len(first["evidence_sha256"]),64)
        second=self.decide(args,"SHADOW_ONLY",now_ms=121)
        self.assertNotEqual(first["evidence_sha256"],second["evidence_sha256"])
        args[3]["resources"][0]["free_bytes"]-=1
        third=self.decide(args,"DEFERRED")
        self.assertNotEqual(first["evidence_sha256"],third["evidence_sha256"])
        self.assertEqual(first["resources"][0]["free_bytes"],FLOORS["ram"]+100)
        args=setup()
        args[3]["resources"][0]["total_bytes"]=100
        args[3]["resources"][0]["free_bytes"]=100
        args[3]["resources"][1]["free_bytes"]=None
        result=self.decide(args,"UNKNOWN","MISSING_RESOURCE_EVIDENCE")
        self.assertEqual(result["resources"][0]["status"],"REFUSED")
        self.assertEqual(result["resources"][1]["status"],"UNKNOWN")

    def test_snapshot_growth_mid_validation_remains_bounded(self):
        from unittest.mock import patch
        args=setup()
        raw=args[3]["resources"]
        original=b._dict
        visits=[]
        def grow_after_first_row(value,fields):
            if fields == b.RESOURCE_FIELDS:
                visits.append(1)
                if len(visits)==1:
                    raw.extend([raw[0]]*10000)
            return original(value,fields)
        with patch.object(b,"_dict",side_effect=grow_after_first_row):
            self.decide(args,"HELD","INVALID_SNAPSHOT")
        self.assertEqual(len(visits),2)
        args=setup()
        raw=args[3]["resources"]
        visits=[]
        def replace_same_length(value,fields):
            if fields == b.RESOURCE_FIELDS:
                visits.append(1)
                if len(visits)==1:
                    raw[1]=dict(raw[1])
            return original(value,fields)
        with patch.object(b,"_dict",side_effect=replace_same_length):
            self.decide(args,"HELD","INVALID_SNAPSHOT")
        self.assertEqual(len(visits),2)

    def test_dict_growth_and_same_length_drift_remain_bounded(self):
        from unittest.mock import patch
        for mode in ("growth","replacement"):
            args=setup()
            raw=args[0]
            original=b._bounded_items
            reads=[]
            def mutate_after_capture(value,count):
                captured=original(value,count)
                if value is raw:
                    reads.append(len(captured))
                    if len(reads)==1:
                        if mode=="growth":
                            raw.update({str(i):i for i in range(10000)})
                        else:
                            raw["estimated_bytes"]=dict(raw["estimated_bytes"])
                self.assertLessEqual(len(captured),count+1)
                return captured
            with patch.object(b,"_bounded_items",side_effect=mutate_after_capture):
                self.decide(args,"HELD","INVALID_FIXTURE_CONTRACT")
            self.assertEqual(len(reads),1 if mode=="growth" else 2)

    def test_no_untrusted_serialization(self):
        # Malformed giant inputs fail before the hash path calls json.dumps.
        from unittest.mock import patch
        args=setup()
        args[0]["x"*100000]=1
        with patch.object(b.json,"dumps",side_effect=AssertionError("unexpected serialization")):
            self.decide(args,"HELD","INVALID_FIXTURE_CONTRACT")


if __name__=="__main__":
    unittest.main()