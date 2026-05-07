"""
run_mlp32h_cicids.py — Train MLP [16→32→16→1] (1089 params) on CICIDS-2017.

Provides a closer capacity comparison to LUT-KAN (4368 params).
Run after run_cicids_experiment.py has generated the data.

Usage:
    python scripts/run_mlp32h_cicids.py
    python scripts/run_mlp32h_cicids.py --seeds 5
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RES  = ROOT / "results"
sys.path.insert(0, str(ROOT))

class MLP(torch.nn.Module):
    def __init__(self, n_in=16, h1=32, h2=16):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_in, h1), torch.nn.ReLU(),
            torch.nn.Linear(h1, h2),  torch.nn.ReLU(),
            torch.nn.Linear(h2, 1)
        )
    def forward(self, x): return self.net(x)

def _bal(X, y, n, seed):
    rng = np.random.default_rng(seed); half = n // 2
    a = np.where(y==1)[0]; b = np.where(y==0)[0]
    idx = np.concatenate([rng.choice(a, min(half,len(a)), replace=False),
                          rng.choice(b, min(half,len(b)), replace=False)])
    rng.shuffle(idx); return X[idx].astype(np.float32), y[idx].astype(int)

def load_data(seed=42):
    Xtr0=np.load(DATA/"X_train.npy"); ytr0=np.load(DATA/"y_train.npy").astype(int)
    Xvl0=np.load(DATA/"X_val.npy");   yvl0=np.load(DATA/"y_val.npy").astype(int)
    Xte0=np.load(DATA/"X_test.npy");  yte0=np.load(DATA/"y_test.npy").astype(int)
    Xtr,ytr=_bal(Xtr0,ytr0,10000,seed); Xvl,yvl=_bal(Xvl0,yvl0,1000,seed+100)
    Xte,yte=_bal(Xte0,yte0,10000,seed+200)
    sc=StandardScaler()
    Xtr=np.clip(sc.fit_transform(Xtr),-3,3).astype(np.float32)/3
    Xvl=np.clip(sc.transform(Xvl),-3,3).astype(np.float32)/3
    Xte=np.clip(sc.transform(Xte),-3,3).astype(np.float32)/3
    return Xtr,ytr,Xvl,yvl,Xte,yte

def train(Xtr,ytr,Xvl,yvl,Xte,yte,seed=42,epochs=500):
    torch.manual_seed(seed)
    model=MLP()
    params=sum(p.numel() for p in model.parameters())
    dl=DataLoader(TensorDataset(torch.tensor(Xtr),torch.tensor(ytr,dtype=torch.float32)),256,shuffle=True)
    Xv=torch.tensor(Xvl); Xe=torch.tensor(Xte,dtype=torch.float32)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    bf,bs,ni,be=-1.,None,0,1; t0=time.perf_counter()
    for ep in range(1,epochs+1):
        model.train()
        for xb,yb in dl:
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(model(xb).squeeze(-1),yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logv=model(Xv).squeeze(-1).numpy()
        vf1=float(f1_score(yvl,(logv>0).astype(int),zero_division=0))
        if vf1>bf:bf=vf1;bs={k:v.clone() for k,v in model.state_dict().items()};be=ep;ni=0
        else:ni+=1
        if ni>=50:break
    model.load_state_dict(bs);model.eval()
    with torch.no_grad():
        loge=model(Xe).squeeze(-1).numpy()
    p=(loge>0).astype(int)
    return {"model":"MLP_32H_16H","dataset":"CICIDS-2017","training":"server Adam float32",
            "params":params,"best_val_f1":round(bf,4),"best_ep":be,
            "total_s":round(time.perf_counter()-t0,1),
            "test_f1":round(float(f1_score(yte,p,zero_division=0)),4),
            "test_roc_auc":round(float(roc_auc_score(yte,loge)),4),"seed":seed}

def main(n_seeds,fast):
    RES.mkdir(exist_ok=True)
    seeds=list(range(42,42+n_seeds)); epochs=200 if fast else 500
    results=[train(*load_data(s),seed=s,epochs=epochs) for s in seeds]
    f1s=[r["test_f1"] for r in results]; aucs=[r["test_roc_auc"] for r in results]
    out={"seeds":seeds,"test_f1_mean":round(float(np.mean(f1s)),4),
         "test_f1_std":round(float(np.std(f1s)),4),
         "test_auc_mean":round(float(np.mean(aucs)),4),
         "test_auc_std":round(float(np.std(aucs)),4),"per_seed":results}
    out.update(results[0])
    (RES/"CICIDS_MLP_32H_16H_server.json").write_text(json.dumps(out,indent=2))
    print(f"F1={out['test_f1_mean']:.4f}±{out['test_f1_std']:.4f}  AUC={out['test_auc_mean']:.4f}")
    print(f"Saved results/CICIDS_MLP_32H_16H_server.json")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seeds",type=int,default=5)
    ap.add_argument("--fast",action="store_true")
    args=ap.parse_args()
    main(args.seeds,args.fast)
