"""Original offline R09 mock contracts and adversarial comparison tests."""
import copy
import itertools
import unittest
from fractions import Fraction
from scripts import pocketrotor_comparator as c


def declaration(name):
    return {"revision": "v0.1.28" if name == "sparecore" else "mock-rev-" + name,
            "artifact_sha256": str(c.ENGINES.index(name) + 1) * 64,
            "model_family": "mock-dense", "checkpoint_revision": "mock-checkpoint",
            "weight_sha256": "a" * 64, "weight_format": "mock-format",
            "quantization": "mock-fp16", "cache_preparation_sha256": "7" * 64,
            "tokenizer_sha256": "b" * 64, "template_sha256": "c" * 64,
            "prompt_sha256": "d" * 64, "reference_sha256": "e" * 64,
            "settings_sha256": "f" * 64, "hardware_sha256": "0" * 64,
            "context_tokens": 128, "input_tokens": 5, "output_tokens": 4,
            "thinking": "off", "device": "cpu"}


def build(pairs=4, seed=369, warmups=1, cache="cold_logical", entries=None):
    return c.freeze_plan(nonce_sha256="9"*64, seed=seed, pairs=pairs, warmups=warmups,
                         cache_status=cache,
                         engines=entries if entries is not None else
                         {name: declaration(name) for name in c.ENGINES},
                         thresholds={"median_gain_bps": 500, "faster_fraction_bps": 7500})


def metrics(wall=100):
    return {"setup_ns": 30, "wall_ns": wall, "ttft_ns": 20, "prefill_ns": 15, "decode_ns": 50,
            "decoded_after_first": 3, "peak_ram_bytes": 1000, "peak_vram_bytes": None,
            "physical_read_bytes": None, "physical_write_bytes": None,
            "energy_microjoules": None}


def records(p, wall_by_arm=None):
    wall_by_arm = wall_by_arm or {"phistream": 100, "ollama": 125,
                                 "llama.cpp": 100, "sparecore": 80}
    return [c.make_mock_receipt(p, i, status="OK", metrics=metrics(wall_by_arm[s["engine"]]),
            quality={"greedy_match_count":4, "task_correct":True})
            for i,s in enumerate(p["slots"])]


class ComparatorTest(unittest.TestCase):
    def test_balanced_deterministic_and_exact_receipts(self):
        for pairs,warmups,seed in itertools.product(range(4,21,2),range(3),range(5)):
            p = build(pairs,seed,warmups)
            self.assertEqual(c.plan_sha256(p),c.plan_sha256(build(pairs,seed,warmups)))
            for name in c.ENGINES[1:]:
                rows=[r for r in p["slots"] if r["comparison"]==name]
                self.assertEqual(len(rows),2*(pairs+warmups))
                trial=[r for r in rows if r["stage"]=="trial"]
                self.assertEqual(sum(r["engine"]=="phistream" for r in trial[::2]),pairs//2)
                for index in range(pairs):
                    self.assertEqual({r["engine"] for r in trial if r["pair"]==index},
                                     {"phistream",name})

    def test_positive_tie_and_negative_retained(self):
        p=build()
        result=c.evaluate(p,list(reversed(records(p))))
        self.assertEqual(result["authority"],"NONE")
        self.assertEqual(result["field_status"],"HELD_FIELD")
        for name,expected in (("ollama",Fraction(1,5)),("llama.cpp",Fraction(0)),
                              ("sparecore",Fraction(-1,4))):
            score=result["comparisons"][name]["mock_score"]
            d=score["median_relative_phistream_wall_gain"]
            self.assertEqual(Fraction(d["numerator"],d["denominator"]),expected)
            self.assertEqual(score["passes_frozen_mock_thresholds"],name=="ollama")
        for arm in result["comparisons"]["ollama"]["arms"].values():
            self.assertEqual(arm["ttft_ns"]["p50"],20)
            self.assertEqual(arm["prefill_ns"]["p95"],15)
            self.assertEqual(arm["decode_tokens_per_second"]["p50"],
                             {"numerator":60000000,"denominator":1})
            for k in ("peak_vram_bytes","physical_read_bytes","energy_microjoules"):
                self.assertEqual(arm[k]["status"],"UNKNOWN")
                self.assertIsNone(arm[k]["p95"])

    def test_nearest_rank_and_partial_failures(self):
        p=build()
        r=records(p)
        indexes=[i for i,s in enumerate(p["slots"]) if s["comparison"]=="ollama"
                 and s["engine"]=="phistream" and s["stage"]=="trial"]
        for index,wall in zip(indexes,(80,90,100,110)):
            r[index]["metrics"]["wall_ns"]=wall
        report=c.evaluate(p,r)["comparisons"]["ollama"]
        self.assertEqual(report["arms"]["phistream"]["wall_ns"]["p50"],90)
        self.assertEqual(report["arms"]["phistream"]["wall_ns"]["p95"],110)
        for status in ("FAILED","UNAVAILABLE","CANCELLED","UNKNOWN"):
            changed=copy.deepcopy(r)
            changed[indexes[0]]["status"]=status
            result=c.evaluate(p,changed)
            self.assertEqual(result["records"][indexes[0]]["status"],status)
            self.assertEqual(result["comparisons"]["ollama"]["disposition"],"HOLD_INCOMPLETE")
            self.assertIsNone(result["comparisons"]["ollama"]["mock_score"])
            self.assertEqual(result["comparisons"]["ollama"]["arms"]["phistream"]["wall_ns"]["status"],"UNKNOWN")
        result=c.evaluate(p,[r[0]])
        self.assertFalse(result["records"][1]["received"])
        self.assertEqual(result["records"][1]["status"],"UNKNOWN")
        self.assertIsNone(result["comparisons"]["ollama"]["mock_score"])

    def test_weights_and_config_mismatch_separate(self):
        for key,value in (("weight_sha256",None),("weight_sha256","1"*64),
                          ("quantization","mock-q4"),("weight_format", "gguf"),
                          ("weight_format", "UNKNOWN"),("cache_preparation_sha256",None),
                          ("cache_preparation_sha256","8"*64),("hardware_sha256","2"*64),
                          ("thinking","on"),("settings_sha256","3"*64),
                          ("tokenizer_sha256","4"*64),("template_sha256","5"*64),
                          ("prompt_sha256","6"*64),("device","cuda")):
            entries={n:declaration(n) for n in c.ENGINES[:3]}
            entries["ollama"][key]=value
            p=build(entries=entries)
            result=c.evaluate(p,records(p))["comparisons"]
            self.assertEqual(result["ollama"]["disposition"],"HOLD_CONFIG_OR_WEIGHT")
            self.assertIsNone(result["ollama"]["mock_score"])
            if key!="weight_sha256":
                self.assertIn(key,result["ollama"]["config_differences"])
            else:
                self.assertEqual(result["ollama"]["weight_identity"],
                                 "UNKNOWN" if value is None else "NON_EQUIVALENT")
            self.assertEqual(result["llama.cpp"]["disposition"],"MOCK_COMPARABLE")
        p=build(cache="UNKNOWN")
        self.assertEqual(c.evaluate(p,records(p))["comparisons"]["ollama"]["disposition"],
                         "HOLD_CONFIG_OR_WEIGHT")

    def test_stale_receipt_and_tampering(self):
        p=build()
        r=records(p)
        other=copy.deepcopy(p)
        other["nonce_sha256"]="8"*64
        with self.assertRaises(ValueError): c.evaluate(other,r)
        for field,value in (("authority","READY"),("classification","MEASURED"),
                            ("engine_sha256","1"*64),("cache_status","warm_logical"),
                            ("fresh_engine",False),("slot",True),("status","PASS"),
                            ("weight_format","gguf"),("cache_preparation_sha256","8"*64),
                            ("cache_preparation_sha256",None),("schema","phistream.pocketrotor.comparator.v1")):
            bad=copy.deepcopy(r)
            bad[0][field]=value
            with self.assertRaises(ValueError): c.evaluate(p,bad)
        with self.assertRaises(ValueError): c.evaluate(p,[r[0],r[0]])
        changed=copy.deepcopy(p)
        changed["slots"][0]["engine"]="sparecore"
        with self.assertRaises(ValueError): c.plan_sha256(changed)

    def test_timing_and_quality_refusals(self):
        p=build()
        r=records(p)
        for field,value in (("wall_ns",0),("ttft_ns",101),("prefill_ns",21),
                            ("decode_ns",90),("decoded_after_first",1),
                            ("decoded_after_first",True),("peak_ram_bytes",float("inf")),
                            ("peak_vram_bytes",-1),("energy_microjoules",10**100)):
            bad=copy.deepcopy(r)
            bad[0]["metrics"][field]=value
            with self.assertRaises(ValueError): c.evaluate(p,bad)
        bad=copy.deepcopy(r)
        bad[0]["quality"]["greedy_match_count"]=3
        result=c.evaluate(p,bad)["comparisons"]["ollama"]
        self.assertEqual(result["disposition"],"HOLD_QUALITY")
        self.assertIsNone(result["mock_score"])
        bad=copy.deepcopy(r)
        i=next(i for i,s in enumerate(p["slots"]) if s["stage"]=="trial")
        bad[i]["metrics"]["wall_ns"]=None
        result=c.evaluate(p,bad)["comparisons"]["ollama"]
        self.assertEqual(result["disposition"],"UNKNOWN_TIMING")
        bad[i]["metrics"]["ttft_ns"]=None
        result=c.evaluate(p,bad)["comparisons"]["ollama"]["arms"][p["slots"][i]["engine"]]
        self.assertEqual(result["ttft_ns"]["known_count"],3)
        self.assertIsNone(result["ttft_ns"]["p50"])
        optional=copy.deepcopy(r)
        optional[i]["metrics"]["setup_ns"]=None
        result=c.evaluate(p,optional)["comparisons"]["ollama"]
        self.assertIsNotNone(result["mock_score"])
        self.assertEqual(result["arms"][p["slots"][i]["engine"]]["setup_ns"]["status"],"UNKNOWN")

    def test_invalid_schema_and_bounds(self):
        for kwargs in ({"pairs":3},{"pairs":21},{"pairs":5},{"warmups":3},{"seed":-1},
                       {"seed":True},{"cache":"physical_cold"}):
            with self.assertRaises(ValueError): build(**kwargs)
        for key,value in (("artifact_sha256","a"*65),("prompt_sha256",None),
                          ("context_tokens",3),("model_family","a"*100000),
                          ("output_tokens",0),("settings_sha256","A"*64)):
            entries={n:declaration(n) for n in c.ENGINES}
            entries["phistream"][key]=value
            with self.assertRaises(ValueError): build(entries=entries)
        entries={n:declaration(n) for n in c.ENGINES}
        entries["sparecore"]["revision"]="v0.1.29"
        with self.assertRaises(ValueError): build(entries=entries)
        p=build()
        p["x"*100000]=10**100
        with self.assertRaises(ValueError): c.plan_sha256(p)

    def test_explicit_warm_recipe_and_unknown_format(self):
        entries={n:declaration(n) for n in c.ENGINES[:3]}
        entries["ollama"]["cache_preparation_sha256"]=None
        with self.assertRaises(ValueError): build(cache="warm_logical",entries=entries)
        entries["ollama"]["cache_preparation_sha256"]="8"*64
        p=build(cache="warm_logical",entries=entries)
        result=c.evaluate(p,records(p))["comparisons"]["ollama"]
        self.assertEqual(result["cache_preparation_identity"],"NON_EQUIVALENT")
        self.assertIsNone(result["mock_score"])
        entries["ollama"]["cache_preparation_sha256"]="7"*64
        p=build(cache="warm_logical",entries=entries)
        self.assertEqual(c.evaluate(p,records(p))["comparisons"]["ollama"]["disposition"],
                         "MOCK_COMPARABLE")
        entries["phistream"]["weight_format"]="UNKNOWN"
        entries["ollama"]["weight_format"]="UNKNOWN"
        p=build(entries=entries)
        result=c.evaluate(p,records(p))["comparisons"]["ollama"]
        self.assertEqual(result["weight_format_identity"],"UNKNOWN")
        self.assertIsNone(result["mock_score"])
        entries["phistream"]["weight_format"]="unrecognized"
        with self.assertRaises(ValueError): build(entries=entries)
        for unknown in (None,"UNKNOWN"):
            entries={n:declaration(n) for n in c.ENGINES[:3]}
            entries["phistream"]["quantization"]=unknown
            entries["ollama"]["quantization"]=unknown
            p=build(entries=entries)
            result=c.evaluate(p,records(p))["comparisons"]["ollama"]
            self.assertEqual(result["quantization_identity"],"UNKNOWN")
            self.assertIsNone(result["mock_score"])
        entries={n:declaration(n) for n in c.ENGINES[:3]}
        entries["phistream"]["quantization"]="unrecognized"
        with self.assertRaises(ValueError): build(entries=entries)
        entries={n:declaration(n) for n in c.ENGINES[:3]}
        entries["phistream"]["cache_preparation_sha256"]=None
        entries["ollama"]["cache_preparation_sha256"]=None
        p=build(entries=entries)
        result=c.evaluate(p,records(p))["comparisons"]["ollama"]
        self.assertEqual(result["cache_preparation_identity"],"UNKNOWN")
        self.assertIsNone(result["mock_score"])

    def test_input_snapshot_no_alias_and_optional_third_party(self):
        entries={n:declaration(n) for n in c.ENGINES[:3]}
        p=build(entries=entries); digest=c.plan_sha256(p)
        entries["phistream"]["revision"]="changed"
        self.assertEqual(c.plan_sha256(p),digest)
        r=records(p); report=c.evaluate(p,r)
        r[0]["metrics"]["wall_ns"]=999
        self.assertEqual(report["records"][0]["metrics"]["wall_ns"],100)
        self.assertNotIn("sparecore",report["comparisons"])


if __name__ == "__main__":
    unittest.main()