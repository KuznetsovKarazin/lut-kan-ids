"""
13_server_benchmark.py — Same 10 configurations, server-side training.

Uses IDENTICAL 10K balanced normalized data as script 12 (same seeds).
Compares training time and quality: MCU vs server, LUT-KAN vs Poly-KAN vs MLP.

Usage:
    python scripts/13_server_benchmark.py            # train all 10
    python scripts/13_server_benchmark.py --compare  # compare with MCU results
    python scripts/13_server_benchmark.py --plot     # combined MCU+server plot
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RES  = ROOT / "results"

PATIENCE  = 20
N_TRAIN   = 10000
N_VAL     = 1000
N_EPOCHS  = 100
BATCH     = 256

# Same configs as script 12
CONFIGS = [
    ("lut",  "LUT_KAN_8H_K4L8",  "[16→8→1] K=4 L=8", dict(K=4,L=8,H=8)),
    ("lut",  "LUT_KAN_4H_K4L4",  "[16→4→1] K=4 L=4", dict(K=4,L=4,H=4)),
    ("lut",  "LUT_KAN_2H_K2L4",  "[16→2→1] K=2 L=4", dict(K=2,L=4,H=2)),
    ("poly", "POLY_KAN_4H_D2",   "[16→4→1] deg=2",   dict(deg=2,H=4)),
    ("poly", "POLY_KAN_4H_D3",   "[16→4→1] deg=3",   dict(deg=3,H=4)),
    ("poly", "POLY_KAN_8H_D3",   "[16→8→1] deg=3",   dict(deg=3,H=8)),
    ("poly", "POLY_KAN_8H_D5",   "[16→8→1] deg=5",   dict(deg=5,H=8)),
    ("poly", "POLY_KAN_8H_D7",   "[16→8→1] deg=7",   dict(deg=7,H=8)),
    ("mlp",  "MLP_8H_8H",        "[16→8→8→1]",       dict(h1=8, h2=8)),
    ("mlp",  "MLP_32H_16H",      "[16→32→16→1]",     dict(h1=32,h2=16)),
]

# ── Data (identical to script 12) ─────────────────────────────────────────────

def load_data():
    X_tr=np.load(DATA/"X_train.npy"); y_tr=np.load(DATA/"y_train.npy")
    X_vl=np.load(DATA/"X_val.npy");   y_vl=np.load(DATA/"y_val.npy")
    def bal(X,y,n,seed):
        rng=np.random.default_rng(seed); h=n//2
        a=np.where(y==1)[0]; b=np.where(y==0)[0]
        idx=np.concatenate([rng.choice(a,h,replace=False),rng.choice(b,h,replace=False)])
        rng.shuffle(idx); return X[idx].astype(np.float32), y[idx].astype(np.float32)
    Xtr,ytr=bal(X_tr,y_tr,N_TRAIN,42)
    Xvl,yvl=bal(X_vl,y_vl,N_VAL,43)
    sc=StandardScaler()
    Xtr=np.clip(sc.fit_transform(Xtr),-3,3).astype(np.float32)/3
    Xvl=np.clip(sc.transform(Xvl),   -3,3).astype(np.float32)/3
    return (torch.tensor(Xtr), torch.tensor(ytr),
            torch.tensor(Xvl), torch.tensor(yvl))

# ── Models ─────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    def __init__(self, n_in, h1, h2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in,h1), nn.ReLU(),
            nn.Linear(h1,h2),   nn.ReLU(),
            nn.Linear(h2,1)
        )
        self._n = n_in*h1+h1 + h1*h2+h2 + h2+1
    def forward(self,x): return self.net(x).squeeze(-1)
    def n_params(self): return self._n


class PolyKAN(nn.Module):
    """Chebyshev polynomial KAN — same architecture as MCU Poly-KAN."""
    def __init__(self, n_in, H, deg):
        super().__init__()
        self.n_in=n_in; self.H=H; self.deg=deg; self.nc=deg+1
        # Coefficients: C0[n_in, H, nc], C1[H, 1, nc]
        self.C0 = nn.Parameter(torch.randn(n_in,H,self.nc)*0.1)
        self.C1 = nn.Parameter(torch.randn(H,   1,self.nc)*0.1)
        self.ns = nn.Parameter(torch.zeros(H))
        self.nl = nn.Parameter(torch.zeros(H))  # log_scale

    def _cheby(self, x):
        """x: (N, d) → (N, d, nc) Chebyshev basis."""
        x = x.clamp(-1,1)
        T = [torch.ones_like(x), x]
        for k in range(2, self.nc):
            T.append(2*x*T[-1] - T[-2])
        return torch.stack(T, dim=-1)  # (N, d, nc)

    def forward(self, x):
        # Block 0: z0[j] = sum_i sum_k C0[i,j,k] * T_k(x_i)
        T0 = self._cheby(x)                    # (N, n_in, nc)
        z0 = torch.einsum('bik,ihk->bh', T0, self.C0)  # (N, H)
        h  = torch.tanh((z0 - self.ns) / torch.exp(self.nl))  # norm
        # Block 1
        T1 = self._cheby(h)                    # (N, H, nc)
        z1 = torch.einsum('bik,ihk->bh', T1, self.C1).squeeze(-1)  # (N,)
        return z1

    def n_params(self):
        return self.n_in*self.H*self.nc + self.H*self.nc + self.H*2


class LUTKAN(nn.Module):
    """LUT-KAN using differentiable soft-lookup (straight-through for training)."""
    def __init__(self, n_in, H, K, L):
        super().__init__()
        self.n_in=n_in; self.H=H; self.K=K; self.L=L
        # LUT weights as floats (not quantized during training)
        self.LB0 = nn.Parameter(torch.randn(n_in,H,K*L)*0.1)
        self.LB1 = nn.Parameter(torch.randn(H,  1,K*L)*0.1)
        self.ns  = nn.Parameter(torch.zeros(H))
        self.nl  = nn.Parameter(torch.zeros(H))

    def _lut_eval(self, x, lut):
        """
        x:   (N, d)        inputs in [-1, 1]
        lut: (d, out, K*L) LUT weights
        Returns: (N, out)  piecewise-linear, differentiable w.r.t. lut
        """
        N, d   = x.shape
        out_d  = lut.shape[1]
        KL     = lut.shape[2]
        x      = x.clamp(-1+1e-6, 1-1e-6)
        # Continuous index in [0, KL-1]
        idx_f  = (x + 1) * ((KL - 1) / 2.0)          # (N, d)
        idx_lo = idx_f.long().clamp(0, KL-2)           # (N, d)
        frac   = (idx_f - idx_lo.float())              # (N, d)
        # lut: (d, out, KL), expand batch dim → (N, d, out, KL)
        lut_e  = lut.unsqueeze(0).expand(N, -1, -1, -1)
        # Gather along KL dim (dim=3)
        g_lo = lut_e.gather(3, idx_lo.unsqueeze(-1).unsqueeze(-1)
                              .expand(N, d, out_d, 1)).squeeze(-1)  # (N,d,out)
        g_hi = lut_e.gather(3, (idx_lo+1).clamp(0,KL-1)
                              .unsqueeze(-1).unsqueeze(-1)
                              .expand(N, d, out_d, 1)).squeeze(-1)  # (N,d,out)
        # Linear interp + sum over d
        val = g_lo + frac.unsqueeze(-1) * (g_hi - g_lo)  # (N,d,out)
        return val.sum(1)  # (N, out)

    def forward(self, x):
        z0 = self._lut_eval(x, self.LB0)           # (N, H)
        h  = torch.tanh((z0 - self.ns) / torch.exp(self.nl))
        z1 = self._lut_eval(h, self.LB1).squeeze(-1) # (N,)
        return z1

    def n_params(self):
        return self.n_in*self.H*self.K*self.L + self.H*self.K*self.L + self.H*2


# ── Training ───────────────────────────────────────────────────────────────────

def train_model(model, Xtr, ytr, Xvl, yvl, model_id, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    Xtr,ytr,Xvl,yvl = Xtr.to(device),ytr.to(device),Xvl.to(device),yvl.to(device)

    opt  = torch.optim.Adam(model.parameters(), lr=lr)
    best_f1, best_ep, no_imp = 0.0, 0, 0
    history = []
    t0 = time.perf_counter()

    ds = torch.utils.data.TensorDataset(Xtr, ytr)
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True)

    for ep in range(1, N_EPOCHS+1):
        model.train()
        ep_t = time.perf_counter()
        total_loss = 0
        for xb, yb in dl:
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(xb)

        ep_s = time.perf_counter() - ep_t
        ts   = time.perf_counter() - t0

        model.eval()
        with torch.no_grad():
            logits = model(Xvl).cpu().numpy()
        preds = (logits > 0).astype(int)
        f1    = float(f1_score(yvl.cpu().numpy(), preds, zero_division=0))

        if f1 > best_f1: best_f1=f1; best_ep=ep; no_imp=0
        else: no_imp+=1

        history.append({"ep":ep,"loss":round(total_loss/N_TRAIN,4),
                        "f1":round(f1,4),"bf":round(best_f1,4),
                        "es":round(ep_s,2),"ts":round(ts,1)})

        if ep % 10 == 0 or ep <= 3:
            print(f"  ep{ep:3d} loss={total_loss/N_TRAIN:.4f} f1={f1:.4f} "
                  f"best={best_f1:.4f} ep_s={ep_s:.2f}s ts={ts:.0f}s")

        if no_imp >= PATIENCE:
            print(f"  Early stop at ep {ep}")
            break

    total_s = time.perf_counter() - t0
    avg_ep_s = total_s / ep

    # Final metrics with logits for ROC-AUC
    model.eval()
    with torch.no_grad():
        logits_all = model(Xvl).cpu().numpy()
    probs = 1/(1+np.exp(-logits_all))
    preds = (probs > 0.5).astype(int)
    labels = yvl.cpu().numpy().astype(int)
    tp=((preds==1)&(labels==1)).sum(); fp=((preds==1)&(labels==0)).sum()
    fn=((preds==0)&(labels==1)).sum(); tn=((preds==0)&(labels==0)).sum()
    prec = tp/(tp+fp) if tp+fp else 0; rec = tp/(tp+fn) if tp+fn else 0
    final_f1 = 2*prec*rec/(prec+rec) if prec+rec else 0

    return {
        "model":          model_id,
        "params":         model.n_params(),
        "device":         str(device),
        "best_f1":        round(best_f1, 4),
        "best_ep":        best_ep,
        "final_f1":       round(final_f1, 4),
        "hw_f1":          round(final_f1, 4),
        "hw_acc":         round((tp+tn)/len(labels), 4),
        "hw_roc_auc":     round(float(roc_auc_score(labels, probs)), 4),
        "hw_pr_auc":      round(float(average_precision_score(labels, probs)), 4),
        "total_s":        round(total_s, 1),
        "avg_ep_s":       round(avg_ep_s, 2),
        "time_to_best_s": round(best_ep * avg_ep_s, 1),
        "optimizer":      "Adam",
        "batch_size":     BATCH,
        "n_train":        N_TRAIN,
        "history":        history,
    }


# ── Compare ────────────────────────────────────────────────────────────────────

def compare_all():
    """Side-by-side MCU vs Server table."""
    print("\n" + "="*118)
    print("  MCU vs SERVER BENCHMARK COMPARISON  (same 10K data, same 10 configs)")
    print("="*118)
    print(f"{'Model':<22} {'Params':>6}  "
          f"{'MCU F1':>7} {'MCU TtB(s)':>10} {'MCU s/ep':>8}  "
          f"{'SRV F1':>7} {'SRV TtB(s)':>10} {'SRV s/ep':>8}  "
          f"{'F1 δ':>6}  Type")
    print("-"*118)

    for _,mid,arch,_ in CONFIGS:
        mcu_p = RES / f"{mid}_ondev.json"
        srv_p = RES / f"{mid}_server.json"
        mcu = json.load(open(mcu_p)) if mcu_p.exists() else {}
        srv = json.load(open(srv_p)) if srv_p.exists() else {}
        kind = "LUT-KAN" if "LUT" in mid else ("Poly-KAN" if "POLY" in mid else "MLP")

        mcu_f1   = f"{mcu.get('best_f1',0):.4f}" if mcu else "—"
        mcu_ttb  = f"{mcu.get('time_to_best_s','?')}" if mcu else "—"
        mcu_ep   = f"{mcu.get('avg_ep_s','?')}" if mcu else "—"
        srv_f1   = f"{srv.get('best_f1',0):.4f}" if srv else "—"
        srv_ttb  = f"{srv.get('time_to_best_s','?')}" if srv else "—"
        srv_ep   = f"{srv.get('avg_ep_s','?')}" if srv else "—"
        delta    = ""
        if mcu and srv:
            d = srv.get("best_f1",0) - mcu.get("best_f1",0)
            delta = f"{d:+.4f}"

        print(f"{mid:<22} {mcu.get('params',srv.get('params','?')):>6}  "
              f"{mcu_f1:>7} {mcu_ttb:>10} {mcu_ep:>8}  "
              f"{srv_f1:>7} {srv_ttb:>10} {srv_ep:>8}  "
              f"{delta:>6}  {kind}")

    print("-"*118)
    print("\nKey: TtB = time to best F1 (best_epoch × avg_ep_s)")
    print("     Server uses Adam optimizer, batch=256, same 10K normalized data\n")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare",  action="store_true")
    parser.add_argument("--plot",     action="store_true")
    parser.add_argument("--configs",  nargs="*", help="Run only these model IDs")
    args = parser.parse_args()

    RES.mkdir(parents=True, exist_ok=True)

    if args.compare:
        compare_all(); return

    if args.plot:
        plot_comparison(); return

    # Train all (or subset)
    to_run = args.configs or [mid for _,mid,_,_ in CONFIGS]

    print(f"[13] Loading data (same 10K balanced normalized as MCU benchmark)...")
    Xtr, ytr, Xvl, yvl = load_data()
    print(f"     train={len(ytr)}  val={len(yvl)}  "
          f"device={'cuda' if torch.cuda.is_available() else 'cpu'}")

    # LR schedule per kind (tuned for Adam batch training)
    LR_MAP = {"lut": 5e-3, "poly": 1e-3, "mlp": 1e-3}

    for kind, mid, arch, kw in CONFIGS:
        if mid not in to_run:
            continue

        out_path = RES / f"{mid}_server.json"
        if out_path.exists():
            d = json.load(open(out_path))
            print(f"[13] {mid:<30} already done: F1={d.get('best_f1',0):.4f}  "
                  f"TtB={d.get('time_to_best_s','?')}s  (skip)")
            continue

        print(f"\n[13] Training {mid}  ({arch})")
        n_in = 16
        if kind == "lut":
            model = LUTKAN(n_in, kw["H"], kw["K"], kw["L"])
        elif kind == "poly":
            model = PolyKAN(n_in, kw["H"], kw["deg"])
        else:
            model = MLP(n_in, kw["h1"], kw["h2"])

        print(f"     params={model.n_params()}")
        result = train_model(model, Xtr, ytr, Xvl, yvl, mid, lr=LR_MAP[kind])

        result["arch"] = arch
        result["kind"] = {"lut":"LUT-KAN","poly":"Poly-KAN","mlp":"MLP"}[kind]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"     Saved: F1={result['best_f1']:.4f}  TtB={result['time_to_best_s']:.1f}s  "
              f"ROC={result['hw_roc_auc']:.4f}")

    print(f"\n[13] Done. Run --compare for MCU vs Server table.")


if __name__ == "__main__":
    main()
