"""
run_toniot_5seed.py — Run LUT-KAN server + on-device sim on TON_IoT with 5 seeds.

Produces results/TON_IoT_LUT_KAN_8H_K4L8_server_5seed.json
         results/TON_IoT_LUT_KAN_8H_K4L8_ondev_5seed.json

Requires data/processed/ to contain TON_IoT data
(run scripts/01_prepare_features.py --csv data/train_test_network.csv first).

Usage:
    python scripts/run_toniot_5seed.py
    python scripts/run_toniot_5seed.py --fast   # 200 epochs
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

from src.lut_kan import LUTKANStack
from src.lut_kan.training_utils import ema_update_norms, freeze_norms, trainable_params

LR_SERVER = 1e-3
LR_ONDEV  = 0.1   
N_TRAIN, N_VAL = 10_000, 1_000


def _bal(X, y, n, seed):
    rng = np.random.default_rng(seed); half = n // 2
    a = np.where(y==1)[0]; b = np.where(y==0)[0]
    idx = np.concatenate([rng.choice(a,min(half,len(a)),replace=False),
                          rng.choice(b,min(half,len(b)),replace=False)])
    rng.shuffle(idx); return X[idx].astype(np.float32), y[idx].astype(int)


def load_data(seed=42):
    Xtr0=np.load(DATA/"X_train.npy"); ytr0=np.load(DATA/"y_train.npy").astype(int)
    Xvl0=np.load(DATA/"X_val.npy");   yvl0=np.load(DATA/"y_val.npy").astype(int)
    Xte0=np.load(DATA/"X_test.npy");  yte0=np.load(DATA/"y_test.npy").astype(int)
    Xtr,ytr=_bal(Xtr0,ytr0,N_TRAIN,seed)
    Xvl,yvl=_bal(Xvl0,yvl0,N_VAL,  seed+100)
    sc=StandardScaler()
    Xtr=np.clip(sc.fit_transform(Xtr),-3,3).astype(np.float32)/3
    Xvl=np.clip(sc.transform(Xvl),   -3,3).astype(np.float32)/3
    Xte=np.clip(sc.transform(_bal(Xte0,yte0,10_000,seed+200)[0]),-3,3).astype(np.float32)/3
    yte=_bal(Xte0,yte0,10_000,seed+200)[1]
    return Xtr,ytr,Xvl,yvl,Xte,yte


def _m(logits,y):
    p=(logits>0).astype(int)
    return {"f1":round(float(f1_score(y,p,zero_division=0)),4),
            "roc_auc":round(float(roc_auc_score(y,logits)),4)}


def train_server(Xtr,ytr,Xvl,yvl,Xte,yte,epochs,seed):
    torch.manual_seed(seed)
    model=LUTKANStack(dims=[16,8,1],K=4,L=8); freeze_norms(model)
    dl=DataLoader(TensorDataset(torch.tensor(Xtr),
                  torch.tensor(ytr,dtype=torch.float32)),batch_size=256,shuffle=True)
    Xv=torch.tensor(Xvl); Xe=torch.tensor(Xte,dtype=torch.float32)
    opt=torch.optim.Adam(trainable_params(model),lr=LR_SERVER)
    best_f1,best_state,no_imp,best_ep=-1.0,None,0,1; t0=time.perf_counter()
    for ep in range(1,epochs+1):
        model.train()
        for xb,yb in dl:
            ema_update_norms(model,xb,alpha=0.05); opt.zero_grad()
            F.binary_cross_entropy_with_logits(model(xb).squeeze(-1),yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad(): vf1=float(f1_score(yvl,(model(Xv).squeeze(-1).numpy()>0).astype(int),zero_division=0))
        if vf1>best_f1: best_f1=vf1; best_state={k:v.clone() for k,v in model.state_dict().items()}; best_ep=ep; no_imp=0
        else: no_imp+=1
        if no_imp>=50: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad(): m=_m(model(Xe).squeeze(-1).numpy(),yte)
    return {"model":"LUT_KAN_8H_K4L8","dataset":"TON_IoT","training":"server Adam",
            "best_val_f1":round(best_f1,4),"best_ep":best_ep,
            "total_s":round(time.perf_counter()-t0,1),
            "test_f1":m["f1"],"test_roc_auc":m["roc_auc"],"seed":seed}


def train_ondev(Xtr,ytr,Xvl,yvl,Xte,yte,epochs,seed):
    torch.manual_seed(seed)
    model=LUTKANStack(dims=[16,8,1],K=4,L=8); freeze_norms(model)
    Xv=torch.tensor(Xvl); Xe=torch.tensor(Xte,dtype=torch.float32)
    best_f1,best_state,no_imp,best_ep=-1.0,None,0,1; t0=time.perf_counter()
    for ep in range(1,epochs+1):
        model.train()
        rng=np.random.default_rng(seed*1000+ep)
        for idx in rng.permutation(len(Xtr)):
            xb=torch.tensor(Xtr[idx:idx+1]); yb=torch.tensor([float(ytr[idx])])
            model.zero_grad()
            F.binary_cross_entropy_with_logits(model(xb).float().squeeze(-1),yb).backward()
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None: p.data-=LR_ONDEV*p.grad.to(torch.float16).to(torch.float32)
        model.eval()
        with torch.no_grad(): vf1=float(f1_score(yvl,(model(Xv).squeeze(-1).numpy()>0).astype(int),zero_division=0))
        if vf1>best_f1: best_f1=vf1; best_state={k:v.clone() for k,v in model.state_dict().items()}; best_ep=ep; no_imp=0
        else: no_imp+=1
        if no_imp>=50: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad(): m=_m(model(Xe).squeeze(-1).numpy(),yte)
    return {"model":"LUT_KAN_8H_K4L8","dataset":"TON_IoT","training":"on-device SGD fp16 lr=2.0",
            "best_val_f1":round(best_f1,4),"best_ep":best_ep,
            "total_s":round(time.perf_counter()-t0,1),
            "test_f1":m["f1"],"test_roc_auc":m["roc_auc"],"seed":seed}


def run_seeds(fn,seeds,epochs):
    results=[fn(*load_data(s),epochs=epochs,seed=s) for s in seeds]
    f1s=[r["test_f1"] for r in results]; aucs=[r["test_roc_auc"] for r in results]
    base=results[0].copy()
    base.update({"seeds":seeds,"test_f1_mean":round(float(np.mean(f1s)),4),
                 "test_f1_std":round(float(np.std(f1s)),4),
                 "test_auc_mean":round(float(np.mean(aucs)),4),
                 "test_auc_std":round(float(np.std(aucs)),4),"per_seed":results})
    return base


def main(fast):
    RES.mkdir(exist_ok=True)
    epochs=200 if fast else 500
    seeds=list(range(42,47))
    print(f"[toniot-5seed] Seeds={seeds}  Epochs={epochs}")

    print("\n1/2 Server Adam ...")
    r1=run_seeds(train_server,seeds,epochs)
    (RES/"TON_IoT_LUT_KAN_8H_K4L8_server_5seed.json").write_text(json.dumps(r1,indent=2))
    print(f"  test_f1={r1['test_f1_mean']:.4f}±{r1['test_f1_std']:.4f}  roc_auc={r1['test_auc_mean']:.4f}")

    print("\n2/2 On-device SGD fp16 (lr=0.1) ...")
    r2=run_seeds(train_ondev,seeds,epochs)
    (RES/"TON_IoT_LUT_KAN_8H_K4L8_ondev_5seed.json").write_text(json.dumps(r2,indent=2))
    delta=round(r1["test_f1_mean"]-r2["test_f1_mean"],4)
    print(f"  test_f1={r2['test_f1_mean']:.4f}±{r2['test_f1_std']:.4f}  ΔF1={delta:+.4f}")

    print("\n=== TON_IoT 5-seed summary ===")
    print(f"  Server:    F1={r1['test_f1_mean']:.4f}±{r1['test_f1_std']:.4f}")
    print(f"  On-device: F1={r2['test_f1_mean']:.4f}±{r2['test_f1_std']:.4f}  ΔF1={delta:+.4f}")
    print("\n  Saved: results/TON_IoT_LUT_KAN_8H_K4L8_*_5seed.json")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--fast",action="store_true")
    args=ap.parse_args()
    main(args.fast)
