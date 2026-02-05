# Usage:
#   python train_vae.py \
#   --orig vae_model.py \
#   --root \
#   ../filterbanks_bn \
#   --epochs 300 \
#   --eval-every 1 \
#   --outdir output_vae \
#   --device cuda \
#   --hy_layers 3 \
#   --score-mode maha \
#   --maha-diag \
#   --maha-fit-max 50000 \
#   --amp                                           (optional)

import os
import json
import math
import argparse
import random
from pathlib import Path
from typing import Optional, Dict, Any
from tqdm import tqdm

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, recall_score, precision_score, roc_curve

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

import matplotlib.pyplot as plt
import importlib.util


PARAMS = dict(
    lr=1e-04,
    weight_decay=1e-04,
    batch_size=64,
    freeze_epoch=0,
    beta_max = 0.05,
    beta_warmup_epochs = 100,
)

MSE = 0.5
L1 = 0.5
GRAD_L = 0.0

# τ schedule for latent sampling
TAU_DECAY_START = 30      # epochs
TAU_MIN = 0.5
TAU_MAX = 1.0

ACCUM_STEPS = 1
NUM_WORKERS = 2
PIN_MEMORY = True
EVAL_LIMIT = 15000


# =========================
# Utils
# =========================
def beta_schedule(epoch, beta_max, warmup_epochs):
    if warmup_epochs <= 0:
        return beta_max
    return beta_max * min(epoch / warmup_epochs, 1.0)

def tau_schedule(epoch, total_epochs, decay_start=TAU_DECAY_START, tau_min=TAU_MIN, tau_max=TAU_MAX):
    if epoch <= decay_start:
        return tau_max
    t = (epoch - decay_start) / max(1, (total_epochs - decay_start))
    t = min(max(t, 0.0), 1.0)
    return tau_max - (tau_max - tau_min) * t


def import_original(path: str):
    path = os.path.abspath(path)
    spec = importlib.util.spec_from_file_location("orig_train_ae_ch3", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import original module from: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def plot_history(hist: Dict[str, Any], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    def _plot(key: str, ylabel: str, fname: str):
        ys = hist.get(key, [])
        xs = hist.get("epoch", list(range(len(ys))))
        plt.figure()
        plt.plot(xs, ys)
        plt.xlabel("epoch")
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=200)
        plt.close()

    _plot("train_loss", "train_loss", "loss.png")
    _plot("auroc", "AUROC", "auroc.png")
    _plot("f1", "F1", "f1.png")


# =========================
# Data Loaders
# =========================
def make_loaders(orig, root: str, batch_size: int, num_workers: int, eval_limit: Optional[int]):
    from pathlib import Path as _Path

    train_files = sorted(_Path(root, "train_benign").glob("*.pt"))#*_spec.pt"))
    ben_files   = sorted(_Path(root, "test_benign").glob("*.pt"))#*_spec.pt"))
    adv_files   = sorted(_Path(root, "test_adv").glob("*.pt"))#*_spec.pt"))

    if eval_limit is not None:
        ben_files = ben_files[: int(eval_limit)]
        adv_files = adv_files[: int(eval_limit)]

    train_ds = orig.SpecDataset(train_files)
    ben_ds   = orig.SpecDataset(ben_files)
    adv_ds   = orig.SpecDataset(adv_files)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=PIN_MEMORY, drop_last=False
    )
    ben_loader = DataLoader(
        ben_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=PIN_MEMORY, drop_last=False
    )
    adv_loader = DataLoader(
        adv_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=PIN_MEMORY, drop_last=False
    )
    return train_loader, ben_loader, adv_loader


# =========================
# Loss + scoring
# =========================
def _sobel(x):
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    return dx, dy


def rec_loss_weighted(orig, x, x_r, w_mse, w_grad, w_freq, w_ms):
    mse = F.mse_loss(x_r, x, reduction="none").flatten(1).mean(1)
    l1 = F.l1_loss(x_r, x, reduction="none").flatten(1).mean(1)
    rec = MSE * mse + L1 * l1 
    return rec

def kl_loss(mu, lv):
    kld = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
    return kld

def _cov_shrinkage(S: np.ndarray, lam: float) -> np.ndarray:
    # S: [D,D] sample covariance
    # lam in [0,1]: 0 -> no shrink, 1 -> identity
    D = S.shape[0]
    return (1.0 - lam) * S + lam * np.eye(D, dtype=S.dtype)


@torch.no_grad()
def fit_mahalanobis_on_benign_latents(model, device, benign_loader, max_samples: Optional[int] = None, 
                                shrinkage: float = 0.05, use_diag: bool = False, norm_eps: float = 1e-6):
    """
    Fit Mahalanobis parameters on benign latent means mu
    
    Returns dict with:
      - norm_mean: [D]  (float32)
      - norm_std:  [D]  (float32)
      - mean:      [D]  mean in normalized space
      - inv_cov:   [D,D] or None
      - var:       [D]   if diag
      - diag: bool
    """
    model.eval()
    zs = []
    seen = 0

    for xb in tqdm(benign_loader, desc="fit maha (benign)", leave=False, dynamic_ncols=True):
        xb = xb.to(device, non_blocking=True)
        mu, lv = model._encode(xb)
        zs.append(mu.detach().float().cpu())
        seen += mu.size(0)
        if max_samples is not None and seen >= int(max_samples):
            break

    Z = torch.cat(zs, dim=0)
    if max_samples is not None and Z.size(0) > int(max_samples):
        Z = Z[: int(max_samples)]

    # ---- latent normalization stats on benign mu ----
    Znp = Z.numpy().astype(np.float64)  # [N,D]
    norm_mean = Znp.mean(axis=0)        # [D]
    norm_std  = Znp.std(axis=0, ddof=0) # [D]
    norm_std  = np.maximum(norm_std, float(norm_eps))

    # normalized latents
    Znorm = (Znp - norm_mean) / norm_std

    # fit mean/cov in normalized space
    mu = Znorm.mean(axis=0)             # [D] should be ~0
    X  = Znorm - mu                     # [N,D]

    if use_diag:
        var = X.var(axis=0, ddof=1)     # [D]
        var = np.maximum(var, 1e-12)
        return dict(
            norm_mean=norm_mean.astype(np.float32),
            norm_std=norm_std.astype(np.float32),
            mean=mu.astype(np.float32),
            inv_cov=None,
            var=var.astype(np.float32),
            diag=True,
        )

    S = np.cov(X, rowvar=False, ddof=1)  # [D,D]
    S = _cov_shrinkage(S, float(shrinkage))
    S = (S + S.T) * 0.5                  # symmetrize
    invS = np.linalg.inv(S)

    return dict(
        norm_mean=norm_mean.astype(np.float32),
        norm_std=norm_std.astype(np.float32),
        mean=mu.astype(np.float32),
        inv_cov=invS.astype(np.float32),
        var=None,
        diag=False,
    )


@torch.no_grad()
def mahalanobis_score_from_latent_mean(model, x, maha_params: Dict[str, Any]) -> torch.Tensor:
    """
    Score s(x) = (z-mu)^T inv_cov (z-mu), where z is normalized latent mean:
        z = (mu_latent - norm_mean) / norm_std

    Returns tensor [B].
    """
    mu_lat, lv = model._encode(x)  # [B,D] latent mean

    # apply benign-fitted normalization
    norm_mean = torch.from_numpy(maha_params["norm_mean"]).to(mu_lat.device, dtype=mu_lat.dtype)  # [D]
    norm_std  = torch.from_numpy(maha_params["norm_std"]).to(mu_lat.device, dtype=mu_lat.dtype)   # [D]
    z = (mu_lat - norm_mean) / norm_std

    mean = torch.from_numpy(maha_params["mean"]).to(z.device, dtype=z.dtype)  # [D]
    d = z - mean                                                             # [B,D]

    if maha_params.get("diag", False):
        var = torch.from_numpy(maha_params["var"]).to(z.device, dtype=z.dtype)  # [D]
        return (d * d / var).sum(dim=1)

    inv_cov = torch.from_numpy(maha_params["inv_cov"]).to(z.device, dtype=z.dtype)  # [D,D]
    return torch.einsum("bd,dd,bd->b", d, inv_cov, d)


@torch.no_grad()
def evaluate(model, device, ben_loader, adv_loader, orig, params, score_mode: str, maha_params: Optional[Dict[str, Any]]):
    model.eval()
    sb, sa = [], []
    sb_f, sa_f = [], []
    def _score(xb: torch.Tensor) -> torch.Tensor:
        assert maha_params is not None, "maha_params not fitted"
        return mahalanobis_score_from_latent_mean(model, xb, maha_params)

    for xb in ben_loader:
        xb = xb.to(device, non_blocking=True)
        s = _score(xb)
        sb.append(s.detach().cpu().numpy())

    for xa in adv_loader:
        xa = xa.to(device, non_blocking=True)
        s = _score(xa)
        sa.append(s.detach().cpu().numpy())

    sb = np.concatenate(sb) if len(sb) else np.array([], dtype=np.float32)
    sa = np.concatenate(sa) if len(sa) else np.array([], dtype=np.float32)

    y = np.concatenate([np.zeros_like(sb), np.ones_like(sa)])
    s = np.concatenate([sb, sa])

    au = float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")

    # Threshold by Youden-J
    fpr, tpr, thr = roc_curve(y, s)
    j = tpr - fpr
    thr_best = float(thr[int(np.argmax(j))])

    p = (s >= thr_best).astype(np.int32)
    f1 = float(f1_score(y, p, zero_division=0))
    rec = float(recall_score(y, p, zero_division=0))
    prec = float(precision_score(y, p, zero_division=0))

    # Report FPR/TPR at chosen threshold
    fpr_at = float((sb >= thr_best).mean())
    tpr_at = float((sa >= thr_best).mean())

    return dict(
        auroc=au,
        thr=thr_best,
        f1=f1,
        recall=rec,
        precision=prec,
        fpr=fpr_at,
        tpr=tpr_at,
        mean_ben=float(sb.mean()) if sb.size else float("nan"),
        mean_adv=float(sa.mean()) if sa.size else float("nan"),
    )


# =========================
# Checkpointing
# =========================
def save_checkpoint(path: Path, model, opt, epoch: int, best: Dict[str, Any], hist: Dict[str, Any], params: Dict[str, Any]):
    ckpt = dict(
        epoch=epoch,
        model=model.state_dict(),
        opt=opt.state_dict(),
        best=best,
        hist=hist,
        params=params,
    )
    torch.save(ckpt, path)


def load_checkpoint(path: str, model, opt):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)
    opt.load_state_dict(ckpt["opt"])
    return ckpt


# =========================
# Train
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", type=str, required=True, help="Path to train_ae_ch3.py (original)")
    ap.add_argument("--root", type=str, required=True, help="Dataset root (contains train_benign/test_benign/test_adv)")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--outdir", type=str, default="ae_best_run")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--accum-steps", type=int, default=ACCUM_STEPS)
    ap.add_argument("--eval-limit", type=int, default=EVAL_LIMIT)
    ap.add_argument("--hy_layers", type=int, default=4)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument("--score-mode", type=str, default="maha")
    ap.add_argument("--maha-fit-max", type=int, default=20000, help="Max benign samples used to fit mean/cov (train_benign)")
    ap.add_argument("--maha-shrink", type=float, default=0.05, help="Cov shrinkage (full-cov only)")
    ap.add_argument("--maha-diag", action="store_true", help="Use diagonal covariance (more stable)")

    args = ap.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    outdir = Path(args.outdir + f"_{args.hy_layers}")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "plots").mkdir(exist_ok=True)
    print(f"Hy layers: {args.hy_layers}")

    orig = import_original(args.orig)

    # Force no AMP even if original defines AMP=True
    if hasattr(orig, "AMP"):
        orig.AMP = args.amp

    params = dict(PARAMS)

    train_loader, ben_loader, adv_loader = make_loaders(
        orig, root=args.root, batch_size=params["batch_size"], num_workers=args.num_workers, eval_limit=args.eval_limit
    )

    maha_fit_loader = DataLoader(
        train_loader.dataset, 
        batch_size=train_loader.batch_size,
        shuffle=True,
        num_workers=train_loader.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    model = orig.VariationalAutoEncoder(args.hy_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    
    maha_params = None
    if args.score_mode == "maha":
        # Fit on train_benign distribution for stable benign statistics
        maha_params = fit_mahalanobis_on_benign_latents(
            model=model,
            device=device,
            benign_loader=train_loader,          # <-- uses train_benign
            max_samples=args.maha_fit_max,
            shrinkage=args.maha_shrink,
            use_diag=args.maha_diag,
        )

    use_amp = bool(args.amp) and (device.type == "cuda")
    scaler = GradScaler(device="cuda", enabled=use_amp)
    print(f"AMP: {use_amp}")

    start_epoch = 0
    best = dict(auroc=-1.0, epoch=-1)
    hist = dict(epoch=[], train_loss=[], auroc=[], f1=[], thr=[], recall=[], precision=[], fpr=[], tpr=[])

    if args.resume is not None:
        ckpt = load_checkpoint(args.resume, model, opt)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best = ckpt.get("best", best)
        hist = ckpt.get("hist", hist)

    # save run params
    with open(outdir / "run_params.json", "w") as f:
        json.dump(params, f, indent=2)

    opt.zero_grad(set_to_none=True)

    for epoch in range(start_epoch, args.epochs):
        tau = tau_schedule(epoch, args.epochs)

        model.train()
        
        
        if params["freeze_epoch"] > 0 and epoch == params["freeze_epoch"]:
            for p in model.G.parameters():
                p.requires_grad_(False)

        running = 0.0
        kl_loss_running = 0.0
        rec_loss_running = 0.0
        steps = 0
        
        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:03d}",
            leave=False,
            dynamic_ncols=True,
        )

        for it, xb in enumerate(pbar, start=1):
            xb = xb.to(device, non_blocking=True)
            with autocast(device_type="cuda", enabled=use_amp):
                x_r, mu, lv = model(xb, tau=tau)
                loss_rec = rec_loss_weighted(
                    orig, xb, x_r,
                    w_mse=params["w_mse"],
                    w_grad=params["w_grad"],
                    w_freq=params["w_freq"],
                    w_ms=params["w_ms"],
                ).mean()
                loss_kl = kl_loss(mu, lv)

                beta = beta_schedule(epoch, params["beta_max"], params["beta_warmup_epochs"])
                loss = loss_rec + beta * loss_kl 

            scaler.scale(loss).backward()

            if (it % max(args.accum_steps, 1)) == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            running += float(loss.detach().cpu()) * max(args.accum_steps, 1)
            kl_loss_running += float(loss_kl.detach().cpu())
            rec_loss_running += float(loss_rec.detach().cpu())
            steps += 1

            pbar.set_postfix(
                loss=f"{running / max(steps, 1):.4f}"
            )

        if (len(train_loader) % max(args.accum_steps, 1)) != 0:
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        train_loss_epoch = running / max(steps, 1)
        kl_loss_epoch = kl_loss_running / max(steps, 1)
        rec_loss_epoch = rec_loss_running / max(steps, 1)

        # eval
        metrics = None
        if (epoch % args.eval_every == 0) or (epoch == args.epochs - 1):
            if args.score_mode == "maha":
                # Refit every epoch using current encoder, on a subsample for speed
                maha_params = fit_mahalanobis_on_benign_latents(
                    model=model,
                    device=device,
                    benign_loader=maha_fit_loader,
                    max_samples=args.maha_fit_max,
                    shrinkage=args.maha_shrink,
                    use_diag=args.maha_diag,
                )
            metrics = evaluate(model, device, ben_loader, adv_loader, orig, params, args.score_mode, maha_params)

            if not math.isnan(metrics["auroc"]) and metrics["auroc"] > best.get("auroc", -1.0):
                best = dict(metrics)
                best["epoch"] = epoch
                torch.save(model.state_dict(), outdir / "best_model.pt")
                with open(outdir / "best_metrics.json", "w") as f:
                    json.dump(best, f, indent=2)

        # log history
        hist["epoch"].append(epoch)
        hist["train_loss"].append(float(train_loss_epoch))
        if metrics is None:
            for k in ["auroc", "f1", "thr", "recall", "precision", "fpr", "tpr"]:
                hist[k].append(float("nan"))
        else:
            for k in ["auroc", "f1", "thr", "recall", "precision", "fpr", "tpr"]:
                hist[k].append(float(metrics[k]))

        # checkpoints
        if epoch % 10 == 0:
            save_checkpoint(outdir / "checkpoint_last.pt", model, opt, epoch, best, hist, params)
            if metrics is not None:
                save_checkpoint(outdir / f"checkpoint_epoch{epoch:03d}.pt", model, opt, epoch, best, hist, params)

        # plots
        if (epoch % args.eval_every == 0) or (epoch == args.epochs - 1):
            plot_history(hist, outdir / "plots")

        # console line
        if metrics is None:
            print(f"epoch {epoch:03d} | train_loss {train_loss_epoch:.6f}")
        else:
            print(
                f"epoch {epoch:03d} | train_loss {train_loss_epoch:.6f} | "
                f"kl loss {kl_loss_epoch:.6f} | rec loss {rec_loss_epoch:.6f} | "
                f"beta {beta:6f} | "
                f"AUROC {metrics['auroc']:.6f} F1 {metrics['f1']:.4f} "
                f"TPR {metrics['tpr']:.4f} FPR {metrics['fpr']:.4f} thr {metrics['thr']:.6f} | "
                f"best_AUROC {best.get('auroc', -1.0):.6f} @ep{best.get('epoch', -1)}"
            )

    with open(outdir / "history.json", "w") as f:
        json.dump(hist, f, indent=2)
    with open(outdir / "best_metrics.json", "w") as f:
        json.dump(best, f, indent=2)


if __name__ == "__main__":
    main()

