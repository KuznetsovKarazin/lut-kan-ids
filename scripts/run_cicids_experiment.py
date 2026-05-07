"""
run_cicids_experiment.py — Reproduce key results on CICIDS-2017.

Fixes vs v1:
  1. Test set is BALANCED (10K samples, 50/50) — matches train/val protocol.
     Raw unbalanced test F1 also reported separately in *_raw fields.
  2. On-device lr found by quick sweep (lr=2.0 diverges on CICIDS).
  3. --lr_sweep mode for full sweep before experiment.

Usage:
    python scripts/run_cicids_experiment.py              # auto lr sweep + 1 seed
    python scripts/run_cicids_experiment.py --seeds 5    # multi-seed for paper
    python scripts/run_cicids_experiment.py --fast       # 200 epochs
    python scripts/run_cicids_experiment.py --lr 0.5     # force lr, skip sweep
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RES  = ROOT / "results"
sys.path.insert(0, str(ROOT))

from src.lut_kan import LUTKANStack
from src.lut_kan.training_utils import ema_update_norms, freeze_norms, trainable_params


# ── Data ──────────────────────────────────────────────────────────────────────

def _bal(X, y, n, seed):
    rng = np.random.default_rng(seed); half = n // 2
    a = np.where(y == 1)[0]; b = np.where(y == 0)[0]
    idx = np.concatenate([rng.choice(a, min(half, len(a)), replace=False),
                          rng.choice(b, min(half, len(b)), replace=False)])
    rng.shuffle(idx)
    return X[idx].astype(np.float32), y[idx].astype(int)


def load_data(n_train=10_000, n_val=1_000, n_test=10_000, seed=42):
    """
    Balanced train/val/test (50/50 each) + raw unbalanced test for reference.
    Using balanced test matches the TON_IoT evaluation protocol.
    """
    Xtr0 = np.load(DATA/"X_train.npy"); ytr0 = np.load(DATA/"y_train.npy").astype(int)
    Xvl0 = np.load(DATA/"X_val.npy");   yvl0 = np.load(DATA/"y_val.npy").astype(int)
    Xte0 = np.load(DATA/"X_test.npy");  yte0 = np.load(DATA/"y_test.npy").astype(int)

    Xtr, ytr = _bal(Xtr0, ytr0, n_train, seed)
    Xvl, yvl = _bal(Xvl0, yvl0, n_val,   seed+100)
    Xte, yte  = _bal(Xte0, yte0, n_test,  seed+200)

    sc  = StandardScaler()
    Xtr = np.clip(sc.fit_transform(Xtr), -3, 3).astype(np.float32) / 3
    Xvl = np.clip(sc.transform(Xvl),    -3, 3).astype(np.float32) / 3
    Xte = np.clip(sc.transform(Xte),    -3, 3).astype(np.float32) / 3
    Xraw= np.clip(sc.transform(Xte0.astype(np.float32)), -3, 3) / 3

    return Xtr, ytr, Xvl, yvl, Xte, yte, Xraw, yte0


def _metrics(logits, y):
    p = (logits > 0).astype(int)
    return {"f1":      round(float(f1_score(y, p, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y, logits)), 4),
            "acc":     round(float(accuracy_score(y, p)), 4)}


# ── LUT-KAN server ────────────────────────────────────────────────────────────

def train_server(X_train, y_train, X_val, y_val, X_test, y_test,
                 X_test_raw, y_test_raw,
                 K=4, L=8, hidden=8, epochs=500, lr=1e-3,
                 batch=256, patience=50, seed=42):
    torch.manual_seed(seed)
    model = LUTKANStack(dims=[X_train.shape[1], hidden, 1], K=K, L=L)
    freeze_norms(model)
    Xt = torch.tensor(X_train); yt = torch.tensor(y_train, dtype=torch.float32)
    dl = DataLoader(TensorDataset(Xt, yt), batch_size=batch, shuffle=True)
    Xv = torch.tensor(X_val); Xe = torch.tensor(X_test, dtype=torch.float32)
    Xr = torch.tensor(X_test_raw, dtype=torch.float32)
    opt = torch.optim.Adam(trainable_params(model), lr=lr)
    best_f1, best_state, no_imp, best_ep = -1.0, None, 0, 1
    t0 = time.perf_counter()
    for ep in range(1, epochs+1):
        model.train()
        for xb, yb in dl:
            ema_update_norms(model, xb, alpha=0.05)
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(model(xb).squeeze(-1), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad(): logv = model(Xv).squeeze(-1).numpy()
        vf1 = float(f1_score(y_val, (logv>0).astype(int), zero_division=0))
        if vf1 > best_f1:
            best_f1 = vf1; best_state = {k:v.clone() for k,v in model.state_dict().items()}
            best_ep = ep; no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        me = _metrics(model(Xe).squeeze(-1).numpy(), y_test)
        mr = _metrics(model(Xr).squeeze(-1).numpy(), y_test_raw)
    return {"model": f"LUT_KAN_{hidden}H_K{K}L{L}", "dataset":"CICIDS-2017",
            "training":"server Adam float32", "K":K,"L":L,"hidden":hidden,
            "params": sum(p.numel() for p in model.parameters()),
            "best_val_f1":round(best_f1,4), "best_ep":best_ep,
            "total_s":round(time.perf_counter()-t0,1),
            "test_f1":me["f1"], "test_roc_auc":me["roc_auc"], "test_acc":me["acc"],
            "test_f1_raw":mr["f1"], "test_roc_auc_raw":mr["roc_auc"],
            "note":"test_f1 on balanced 10K; _raw on unbalanced full test", "seed":seed}


# ── On-device SGD sim ─────────────────────────────────────────────────────────

def train_ondevice_sim(X_train, y_train, X_val, y_val, X_test, y_test,
                       X_test_raw, y_test_raw,
                       K=4, L=8, hidden=8, epochs=500, lr=0.5,
                       patience=50, seed=42, verbose=False):
    """SGD batch=1, fp16 grad accumulation. lr=0.5 default for CICIDS."""
    torch.manual_seed(seed)
    model = LUTKANStack(dims=[X_train.shape[1], hidden, 1], K=K, L=L)
    freeze_norms(model)
    Xv = torch.tensor(X_val); Xe = torch.tensor(X_test, dtype=torch.float32)
    Xr = torch.tensor(X_test_raw, dtype=torch.float32)
    best_f1, best_state, no_imp, best_ep = -1.0, None, 0, 1
    history = []; t0 = time.perf_counter()
    for ep in range(1, epochs+1):
        model.train(); ep0 = time.perf_counter()
        rng = np.random.default_rng(seed*1000+ep)
        perm = rng.permutation(len(X_train)); loss_sum = 0.0
        for idx in perm:
            xb = torch.tensor(X_train[idx:idx+1])
            yb = torch.tensor([float(y_train[idx])])
            model.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(xb).float().squeeze(-1), yb)
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.data -= lr * p.grad.to(torch.float16).to(torch.float32)
            loss_sum += loss.item()
        ep_s = time.perf_counter()-ep0
        model.eval()
        with torch.no_grad(): logv = model(Xv).squeeze(-1).numpy()
        vf1 = float(f1_score(y_val, (logv>0).astype(int), zero_division=0))
        if vf1 > best_f1:
            best_f1=vf1; best_state={k:v.clone() for k,v in model.state_dict().items()}
            best_ep=ep; no_imp=0
        else: no_imp+=1
        history.append({"ep":ep,"loss":round(loss_sum/len(X_train),4),
                        "f1":round(vf1,4),"bf":round(best_f1,4),
                        "es":round(ep_s,1),"ts":int(time.perf_counter()-t0)})
        if verbose and ep%10==0:
            print(f"    ep={ep:3d}  vf1={vf1:.4f}  bf={best_f1:.4f}  {ep_s:.1f}s/ep")
        if no_imp >= patience: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        me = _metrics(model(Xe).squeeze(-1).numpy(), y_test)
        mr = _metrics(model(Xr).squeeze(-1).numpy(), y_test_raw)
    return {"model":f"LUT_KAN_{hidden}H_K{K}L{L}","dataset":"CICIDS-2017",
            "training":f"on-device SGD fp16 (sim) lr={lr}","K":K,"L":L,
            "hidden":hidden,"lr":lr,
            "params":sum(p.numel() for p in model.parameters()),
            "best_val_f1":round(best_f1,4),"best_ep":best_ep,
            "early_stop_ep":ep,
            "total_s":round(time.perf_counter()-t0,1),
            "avg_ep_s":round(sum(h["es"] for h in history)/len(history),1),
            "time_to_best_s":next((h["ts"] for h in history if h["ep"]==best_ep),None),
            "test_f1":me["f1"],"test_roc_auc":me["roc_auc"],"test_acc":me["acc"],
            "test_f1_raw":mr["f1"],"test_roc_auc_raw":mr["roc_auc"],
            "note":"test_f1 on balanced 10K; _raw on unbalanced full test",
            "seed":seed,"history":history}


# ── MLP ───────────────────────────────────────────────────────────────────────

class _MLP(torch.nn.Module):
    def __init__(self,n,h):
        super().__init__()
        self.net=torch.nn.Sequential(torch.nn.Linear(n,h),torch.nn.ReLU(),
                                     torch.nn.Linear(h,h),torch.nn.ReLU(),
                                     torch.nn.Linear(h,1))
    def forward(self,x): return self.net(x)


def train_mlp(X_train,y_train,X_val,y_val,X_test,y_test,
              X_test_raw,y_test_raw,
              hidden=8,epochs=500,lr=1e-3,batch=256,patience=50,seed=42):
    torch.manual_seed(seed)
    model=_MLP(X_train.shape[1],hidden)
    Xt=torch.tensor(X_train); yt=torch.tensor(y_train,dtype=torch.float32)
    dl=DataLoader(TensorDataset(Xt,yt),batch_size=batch,shuffle=True)
    Xv=torch.tensor(X_val); Xe=torch.tensor(X_test,dtype=torch.float32)
    Xr=torch.tensor(X_test_raw,dtype=torch.float32)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    best_f1,best_state,no_imp,best_ep=-1.0,None,0,1; t0=time.perf_counter()
    for ep in range(1,epochs+1):
        model.train()
        for xb,yb in dl:
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(model(xb).squeeze(-1),yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad(): logv=model(Xv).squeeze(-1).numpy()
        vf1=float(f1_score(y_val,(logv>0).astype(int),zero_division=0))
        if vf1>best_f1:
            best_f1=vf1; best_state={k:v.clone() for k,v in model.state_dict().items()}
            best_ep=ep; no_imp=0
        else: no_imp+=1
        if no_imp>=patience: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        me=_metrics(model(Xe).squeeze(-1).numpy(),y_test)
        mr=_metrics(model(Xr).squeeze(-1).numpy(),y_test_raw)
    return {"model":f"MLP_{hidden}H","dataset":"CICIDS-2017",
            "training":"server Adam float32",
            "params":sum(p.numel() for p in model.parameters()),
            "best_val_f1":round(best_f1,4),"best_ep":best_ep,
            "total_s":round(time.perf_counter()-t0,1),
            "test_f1":me["f1"],"test_roc_auc":me["roc_auc"],"test_acc":me["acc"],
            "test_f1_raw":mr["f1"],"test_roc_auc_raw":mr["roc_auc"],"seed":seed}


# ── LR sweep ──────────────────────────────────────────────────────────────────

def lr_sweep(Xtr,ytr,Xvl,yvl,
             lrs=(2.0,1.0,0.5,0.2,0.1),epochs=30,K=4,L=8,hidden=8,seed=42):
    print("\n[lr_sweep] Finding best SGD lr …")
    print(f"  {'lr':>6}  {'best_val_f1':>12}  status")
    print("  " + "-"*35)
    best_lr, best_score = lrs[-1], -1.0
    for lr in lrs:
        r = train_ondevice_sim(Xtr,ytr,Xvl,yvl,Xvl,yvl,Xvl,yvl,
                               K=K,L=L,hidden=hidden,epochs=epochs,
                               lr=lr,patience=epochs,seed=seed)
        unique = set(round(h["f1"],2) for h in r["history"])
        status = "DIVERGED" if unique <= {0.0,0.67} else "OK"
        print(f"  {lr:>6.2f}  {r['best_val_f1']:>12.4f}  {status}")
        if status=="OK" and r["best_val_f1"]>best_score:
            best_score=r["best_val_f1"]; best_lr=lr
    print(f"  → best lr={best_lr}  (best_val_f1={best_score:.4f})")
    return best_lr


# ── Multi-seed ────────────────────────────────────────────────────────────────

def run_seeds(fn, seeds, **kwargs):
    results = [fn(**kwargs, seed=s) for s in seeds]
    f1s=[r["test_f1"] for r in results]; aucs=[r["test_roc_auc"] for r in results]
    base=results[0].copy()
    base.update({"seeds":seeds,
                 "test_f1_mean":round(float(np.mean(f1s)),4),
                 "test_f1_std": round(float(np.std(f1s)),4),
                 "test_auc_mean":round(float(np.mean(aucs)),4),
                 "test_auc_std": round(float(np.std(aucs)),4),
                 "per_seed":results})
    return base


# ── Main ─────────────────────────────────────────────────────────────────────

def main(n_seeds,fast,lr_override,do_lr_sweep):
    RES.mkdir(exist_ok=True)
    epochs=200 if fast else 500
    seeds=list(range(42,42+n_seeds))
    print(f"\n[cicids] Seeds={seeds}  Epochs={epochs}")
    print("[cicids] Loading balanced data …")
    Xtr,ytr,Xvl,yvl,Xte,yte,Xraw,yraw=load_data()

    if lr_override is not None:
        best_lr=lr_override; print(f"[cicids] lr={best_lr} (forced)")
    elif do_lr_sweep:
        best_lr=lr_sweep(Xtr,ytr,Xvl,yvl)
    else:
        best_lr=lr_sweep(Xtr,ytr,Xvl,yvl,lrs=(2.0,0.5,0.1),epochs=30)

    kw=dict(X_train=Xtr,y_train=ytr,X_val=Xvl,y_val=yvl,
            X_test=Xte,y_test=yte,X_test_raw=Xraw,y_test_raw=yraw,epochs=epochs)
    results={}

    print("\n[cicids] 1/3 — LUT-KAN server (Adam) …")
    r1=run_seeds(train_server,seeds,**kw)
    results["lut_kan_server"]=r1
    (RES/"CICIDS_LUT_KAN_8H_K4L8_server.json").write_text(json.dumps(r1,indent=2))
    print(f"  test_f1={r1['test_f1_mean']:.4f}±{r1['test_f1_std']:.4f}  roc_auc={r1['test_auc_mean']:.4f}")

    print(f"\n[cicids] 2/3 — LUT-KAN on-device (SGD fp16, lr={best_lr}) …")
    r2=run_seeds(train_ondevice_sim,seeds,**kw,lr=best_lr,verbose=True)
    results["lut_kan_ondev"]=r2
    (RES/"CICIDS_LUT_KAN_8H_K4L8_ondev.json").write_text(json.dumps(r2,indent=2))
    delta=round(r1["test_f1_mean"]-r2["test_f1_mean"],4)
    print(f"  test_f1={r2['test_f1_mean']:.4f}±{r2['test_f1_std']:.4f}  ΔF1={delta:+.4f}")

    print("\n[cicids] 3/3 — MLP baseline (Adam) …")
    r3=run_seeds(train_mlp,seeds,**kw)
    results["mlp_baseline"]=r3
    (RES/"CICIDS_MLP_8H_server.json").write_text(json.dumps(r3,indent=2))
    print(f"  test_f1={r3['test_f1_mean']:.4f}±{r3['test_f1_std']:.4f}")

    print("\n"+"="*65)
    print("  CICIDS-2017  (balanced 10K test, 50/50)")
    print("="*65)
    print(f"  {'Model':<26} {'Test F1':>10} {'±':>7} {'ROC-AUC':>10}")
    print("-"*65)
    for _,res in results.items():
        print(f"  {res['model']:<26} {res['test_f1_mean']:>10.4f}"
              f" {res['test_f1_std']:>7.4f} {res['test_auc_mean']:>10.4f}")
    print("="*65)
    print(f"\n  ΔF1 server→ondev = {delta:+.4f}  (on-device lr={best_lr})")

    summary={"dataset":"CICIDS-2017","seeds":seeds,"ondev_lr":best_lr,
             "models":results,"delta_f1_server_vs_ondev":delta,
             "eval_protocol":"balanced 10K test 50/50; raw unbalanced in *_raw fields"}
    (RES/"CICIDS_summary.json").write_text(json.dumps(summary,indent=2))
    print("[cicids] Saved results/CICIDS_*.json")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seeds",    type=int,   default=1)
    ap.add_argument("--fast",     action="store_true")
    ap.add_argument("--lr",       type=float, default=None)
    ap.add_argument("--lr_sweep", action="store_true")
    args=ap.parse_args()
    main(args.seeds,args.fast,args.lr,args.lr_sweep)
