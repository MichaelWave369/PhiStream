import json
import hashlib
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
from phistream_bounceforge.data import dataset, arrays, features
from phistream_bounceforge.model import Model
from phistream_bounceforge.__main__ import train, verified_model, config_for, preflight

class ForgeTests(unittest.TestCase):
    def test_split(self):
        d=dataset()
        self.assertEqual((len(d["train"]),len(d["holdout"])),(260,64))
        self.assertFalse({tuple(r["x"]) for r in d["train"]}&{tuple(r["x"]) for r in d["holdout"]})
        self.assertEqual(d,dataset())
    def test_features_and_arms(self):
        x,y=arrays(dataset()["train"][:3])
        self.assertEqual(features(x).shape,(3,4,5))
        a,b=Model(anc=True),Model(anc=False)
        self.assertEqual(a.parameters,b.parameters)
        for k in a.p:
            np.testing.assert_array_equal(a.p[k],b.p[k])
        self.assertFalse(np.allclose(a.forward(x)[0],b.forward(x)[0]))
    def test_finite_difference_bptt(self):
        x,y=arrays(dataset()["train"][:5])
        for anc in (False,True):
            m=Model(hidden=8,embedding=5,anc=anc)
            _,_,g=m.loss(x,y,True)
            for key in m.p:
                a=m.p[key]
                for idx in [tuple(0 for _ in a.shape),tuple(s//2 for s in a.shape)]:
                    orig=a[idx]; eps=1e-5
                    a[idx]=orig+eps; hi=m.loss(x,y)[0]
                    a[idx]=orig-eps; lo=m.loss(x,y)[0]
                    a[idx]=orig
                    self.assertAlmostEqual(g[key][idx],(hi-lo)/(2*eps),places=5)
    def test_checkpoint_hash_and_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"trial"
            r=train(root,steps=40,seed=1,dataset_seed=369,hidden=12,depth=2,batch=32,lr=.003,every=10)
            for arm in ("baseline","anc"):
                e=r["arms"][arm]
                self.assertNotEqual(e["initial_sha256"],e["weights_sha256"])
                m=verified_model(root,arm)
                x,y=arrays(dataset()["holdout"])
                self.assertAlmostEqual(m.loss(x,y)[0],e["final"]["holdout_loss"])
            f=root/"anc_weights.npz"
            f.write_bytes(f.read_bytes()+b"tamper")
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                verified_model(root,"anc")
    def test_readonly_preflight_and_approval(self):
        c=config_for(1000,369,369,48,2,64,.003,100)
        p=preflight(c)
        self.assertFalse(p["training_started"])
        self.assertEqual(p["parameters_per_arm"],Model().parameters)
        with self.assertRaises(ValueError):
            config_for(10000,369,369,128,4,256,.003,100)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"not_created"
            r=subprocess.run([sys.executable,"-m","phistream_bounceforge","train",
                              "--output",str(out)],capture_output=True)
            self.assertNotEqual(r.returncode,0)
            self.assertFalse(out.exists())
    def test_rebound_invalid_checkpoint_and_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"run"
            r=train(root,steps=4,seed=1,dataset_seed=369,hidden=12,depth=2,batch=8,lr=.003,every=2)
            f=root/"anc_weights.npz"
            np.savez(f, bad=np.zeros(1))
            r["arms"]["anc"]["weights_sha256"]=hashlib.sha256(f.read_bytes()).hexdigest()
            (root/"receipt.json").write_text(json.dumps(r),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"unexpected tensors"):
                verified_model(root,"anc")
            c=json.loads((root/"config.json").read_text())
            c["hidden"]=100000000
            (root/"config.json").write_text(json.dumps(c),encoding="utf-8")
            r["config_sha256"]=hashlib.sha256((root/"config.json").read_bytes()).hexdigest()
            (root/"receipt.json").write_text(json.dumps(r),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"configuration"):
                verified_model(root,"baseline")
    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                train(Path(tmp),1,1,369,8,1,4,.003,1)

if __name__=="__main__":
    unittest.main()
