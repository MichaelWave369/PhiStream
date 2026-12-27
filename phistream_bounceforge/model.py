"""Small original recurrent next-token predictor and analytical BPTT.

Both arms share shapes, initialization, sample order, training hyperparameters,
and recurrence depth; the baseline masks the additional observed fields.
"""
import numpy as np
from .data import VOCAB, FEATURES, features

class Model:
    def __init__(self, seed=369, hidden=48, embedding=16, depth=2, anc=False):
        self.hidden, self.embedding, self.depth, self.anc = hidden, embedding, depth, anc
        rng = np.random.default_rng(seed)
        self.p = {
            "E": rng.normal(0,.25,(len(VOCAB),embedding)),
            "W": rng.normal(0,1/np.sqrt(embedding+len(FEATURES)),(embedding+len(FEATURES),hidden)),
            "U": rng.normal(0,.6/np.sqrt(hidden),(hidden,hidden)),
            "b": np.zeros(hidden),
            "V": rng.normal(0,1/np.sqrt(hidden),(hidden,9)),
            "c": np.zeros(9),
        }

    @property
    def parameters(self):
        return sum(v.size for v in self.p.values())

    def forward(self,x):
        p=self.p
        f=features(x) if self.anc else np.zeros((*x.shape,len(FEATURES)))
        h=np.zeros((len(x), self.hidden))
        cache=[]
        for t in range(x.shape[1]):
            z=np.concatenate([p["E"][x[:,t]],f[:,t]],axis=-1)
            for _ in range(self.depth):
                prev=h
                h=np.tanh(z@p["W"]+prev@p["U"]+p["b"])
                cache.append((t,z,prev,h))
        logits=h@p["V"]+p["c"]
        return logits,cache

    def loss(self,x,y,grad=False):
        logits,cache=self.forward(x)
        shifted=logits-logits.max(axis=1,keepdims=True)
        exp=np.exp(shifted)
        probs=exp/exp.sum(axis=1,keepdims=True)
        loss=float(np.mean(np.log(exp.sum(axis=1))-shifted[np.arange(len(y)),y]))
        acc=float(np.mean(logits.argmax(axis=1)==y))
        if not grad:
            return loss,acc
        g={k:np.zeros_like(v) for k,v in self.p.items()}
        d=probs.copy()
        d[np.arange(len(y)),y]-=1
        d/=len(y)
        g["V"]=cache[-1][-1].T@d
        g["c"]=d.sum(axis=0)
        dh=d@self.p["V"].T
        for t,z,prev,h in reversed(cache):
            da=dh*(1-h*h)
            g["W"]+=z.T@da
            g["U"]+=prev.T@da
            g["b"]+=da.sum(axis=0)
            dz=da@self.p["W"].T
            np.add.at(g["E"],x[:,t],dz[:,:self.embedding])
            dh=da@self.p["U"].T
        return loss,acc,g

class Adam:
    def __init__(self,p,lr):
        self.lr=lr
        self.m={k:np.zeros_like(v) for k,v in p.items()}
        self.v={k:np.zeros_like(v) for k,v in p.items()}
        self.t=0

    def step(self,p,g):
        norm=float(np.sqrt(sum(np.sum(v*v) for v in g.values())))
        if not np.isfinite(norm):
            raise FloatingPointError("non-finite gradient")
        scale=min(1,1/max(norm,1e-12))
        self.t+=1
        for k in p:
            d=g[k]*scale
            self.m[k]=.9*self.m[k]+.1*d
            self.v[k]=.999*self.v[k]+.001*d*d
            p[k]-=self.lr*(self.m[k]/(1-.9**self.t))/(np.sqrt(self.v[k]/(1-.999**self.t))+1e-8)
        if not all(np.isfinite(v).all() for v in p.values()):
            raise FloatingPointError("non-finite weights")
        return norm
