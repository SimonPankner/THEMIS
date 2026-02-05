#!/usr/bin/env python3
"""
Evaluate a trained VAE anomaly detector on multiple datasets with:

Data layout per dataset root:
  <dataset_root>/
    test_benign/*.pt
    test_adv/*.pt

We split test_benign/test_adv into:
  - validation (for threshold selection + Mahalanobis fit)
  - test (for final reporting)

Example:
    python evaluation.py  --model-def vae_model.py     --ckpt VAE/output_vae/best_model.pt     --datasets filterbanks_bn/ filterbanks_linfpgd/  --hy-layers 3   --maha-diag     --val-frac 0.20     --outdir eval_gtsrb
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
)

import matplotlib as mpl

mpl.rcParams.update({
    # Font sizes
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,

    # Line / marker aesthetics
    "lines.linewidth": 2.0,
    "lines.markersize": 6,

    # Grid
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",

    # Figure
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "figure.figsize": (6.0, 4.0),

    # Fonts
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
})


# -------------------------
# Data
# -------------------------
class SpecDataset(Dataset):
    def __init__(self, files: List[Path]):
        self.files = list(files)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        x = torch.load(self.files[idx], map_location="cpu").float()
        # accept [H,W] or [C,H,W]
        if x.dim() == 2:
            x = x.unsqueeze(0)
        return x


def list_pt_files(root: Path, subdir: str) -> List[Path]:
    p = root / subdir
    if not p.exists():
        raise FileNotFoundError(f"Missing directory: {p}")
    files = sorted(p.glob("*_spec.pt"))
    if not files:
        raise FileNotFoundError(f"No .pt files found in: {p}")
    return files


def build_loader(files: List[Path], batch_size: int, num_workers: int, pin_memory: bool) -> DataLoader:
    ds = SpecDataset(files)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


# -------------------------
# Split logic
# -------------------------
def split_files(files: List[Path], val_frac: float, seed: int) -> Tuple[List[Path], List[Path]]:
    """
    Returns (val_files, test_files). Deterministic shuffle by seed.
    """
    if not (0.0 < val_frac < 1.0):
        raise ValueError("--val-frac must be in (0,1)")

    n = len(files)
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)

    n_val = int(round(n * val_frac))
    n_val = max(1, min(n - 1, n_val))

    val_idx = idx[:n_val]
    test_idx = idx[n_val:]

    files_arr = np.array(files, dtype=object)
    return list(files_arr[val_idx]), list(files_arr[test_idx])


# -------------------------
# Mahalanobis (latent mean)
# -------------------------
def _cov_shrinkage(S: np.ndarray, lam: float) -> np.ndarray:
    D = S.shape[0]
    return (1.0 - lam) * S + lam * np.eye(D, dtype=S.dtype)


@torch.no_grad()
def fit_mahalanobis_on_benign_latents(
    model,
    device: torch.device,
    benign_loader: DataLoader,
    max_samples: Optional[int] = None,
    shrinkage: float = 0.05,
    use_diag: bool = True,
    norm_eps: float = 1e-6,
) -> Dict[str, Any]:
    model.eval()
    zs = []
    seen = 0

    for xb in tqdm(benign_loader, desc="fit maha (val benign)", leave=False, dynamic_ncols=True):
        xb = xb.to(device, non_blocking=True)
        mu, lv = model._encode(xb)  # [B,D]
        zs.append(mu.detach().float().cpu())
        seen += mu.size(0)
        if max_samples is not None and seen >= int(max_samples):
            break

    Z = torch.cat(zs, dim=0)
    if max_samples is not None and Z.size(0) > int(max_samples):
        Z = Z[: int(max_samples)]

    Znp = Z.numpy().astype(np.float64)           # [N,D]
    norm_mean = Znp.mean(axis=0)                 # [D]
    norm_std  = Znp.std(axis=0, ddof=0)          # [D]
    norm_std  = np.maximum(norm_std, float(norm_eps))

    Znorm = (Znp - norm_mean) / norm_std
    mu0 = Znorm.mean(axis=0)                     # [D]
    X = Znorm - mu0                              # [N,D]

    if use_diag:
        var = X.var(axis=0, ddof=1)
        var = np.maximum(var, 1e-12)
        return dict(
            norm_mean=norm_mean.astype(np.float32),
            norm_std=norm_std.astype(np.float32),
            mean=mu0.astype(np.float32),
            inv_cov=None,
            var=var.astype(np.float32),
            diag=True,
        )

    S = np.cov(X, rowvar=False, ddof=1)
    S = _cov_shrinkage(S, float(shrinkage))
    S = (S + S.T) * 0.5
    invS = np.linalg.inv(S)

    return dict(
        norm_mean=norm_mean.astype(np.float32),
        norm_std=norm_std.astype(np.float32),
        mean=mu0.astype(np.float32),
        inv_cov=invS.astype(np.float32),
        var=None,
        diag=False,
    )


@torch.no_grad()
def mahalanobis_score_from_latent_mean(model, x: torch.Tensor, maha: Dict[str, Any]) -> torch.Tensor:
    mu_lat, lv = model._encode(x)  # [B,D]

    norm_mean = torch.from_numpy(maha["norm_mean"]).to(mu_lat.device, dtype=mu_lat.dtype)
    norm_std  = torch.from_numpy(maha["norm_std"]).to(mu_lat.device, dtype=mu_lat.dtype)
    z = (mu_lat - norm_mean) / norm_std

    mean = torch.from_numpy(maha["mean"]).to(z.device, dtype=z.dtype)
    d = z - mean

    if maha.get("diag", False):
        var = torch.from_numpy(maha["var"]).to(z.device, dtype=z.dtype)
        return (d * d / var).sum(dim=1)

    inv_cov = torch.from_numpy(maha["inv_cov"]).to(z.device, dtype=z.dtype)
    return torch.einsum("bd,dd,bd->b", d, inv_cov, d)


@torch.no_grad()
def score_loader_maha(model, device, loader: DataLoader, maha: Dict[str, Any]) -> np.ndarray:
    model.eval()
    scores = []
    for xb in tqdm(loader, desc="scoring", leave=False, dynamic_ncols=True):
        xb = xb.to(device, non_blocking=True)
        s = mahalanobis_score_from_latent_mean(model, xb, maha)
        scores.append(s.detach().float().cpu().numpy())
    return np.concatenate(scores) if scores else np.array([], dtype=np.float32)


# -------------------------
# Threshold selection
# -------------------------
def threshold_at_fpr(ben_scores: np.ndarray, target_fpr: float) -> float:
    # P(score >= thr | benign) = target_fpr  -> thr is (1-target_fpr) quantile
    return float(np.quantile(ben_scores, 1.0 - target_fpr))


def best_threshold_by_f1(y_val: np.ndarray, s_val: np.ndarray) -> float:
    """
    Maximize F1 on validation. Evaluate at score-change points.
    """
    order = np.argsort(-s_val)
    s = s_val[order]
    y = y_val[order].astype(np.int32)

    P = int(y.sum())
    if P == 0:
        return float(np.max(s) + 1e-6)

    tp = 0
    fp = 0
    best_f1 = -1.0
    best_thr = float(s[0])

    for i in range(len(s)):
        if y[i] == 1:
            tp += 1
        else:
            fp += 1

        is_last = (i == len(s) - 1)
        score_changes = (not is_last) and (s[i] != s[i + 1])
        if score_changes or is_last:
            pred_pos = tp + fp
            precision = tp / pred_pos if pred_pos > 0 else 0.0
            recall = tp / P
            f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

            thr = float(s[i])
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr

    return best_thr


def threshold_by_youden_j(y_val: np.ndarray, s_val: np.ndarray) -> float:
    """
    Select threshold maximizing Youden's J = TPR - FPR on validation.
    """
    fpr, tpr, thr = roc_curve(y_val, s_val)
    j = tpr - fpr
    idx = int(np.argmax(j))
    return float(thr[idx])


def compute_metrics_at_threshold(y: np.ndarray, s: np.ndarray, thr: float) -> Dict[str, float]:
    pred = (s >= thr).astype(np.int32)
    return dict(
        thr=float(thr),
        f1=float(f1_score(y, pred, zero_division=0)),
        acc=float(accuracy_score(y, pred)),
        prec=float(precision_score(y, pred, zero_division=0)),
        rec=float(recall_score(y, pred, zero_division=0)),
   )


def realized_rates(ben_scores: np.ndarray, adv_scores: np.ndarray, thr: float) -> Dict[str, float]:
    fpr = float((ben_scores >= thr).mean()) if ben_scores.size else float("nan")
    tpr = float((adv_scores >= thr).mean()) if adv_scores.size else float("nan")
    return {"fpr": fpr, "tpr": tpr}


# -------------------------
# Plotting
# -------------------------
def save_roc_plot(out_path: Path, dataset_name: str, y: np.ndarray, s: np.ndarray):
    fpr, tpr, _ = roc_curve(y, s)
    au = roc_auc_score(y, s) if len(np.unique(y)) == 2 else float("nan")
    auc_inv = roc_auc_score(y, -s)
    
    plt.figure()
    plt.plot(fpr, tpr, label=f"{dataset_name} (AUROC={au:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC (TEST): {dataset_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_roc_all_datasets(out_path: Path, curves):
    fig, ax = plt.subplots()

    cmap = plt.get_cmap("tab10")  # colorblind-safe
    for i, (name, fpr, tpr, au) in enumerate(curves):
        ax.plot(fpr, tpr, color=cmap(i), label=f"{name} (AUROC={au:.3f})")

    ax.plot([0, 1], [0, 1], linestyle=":", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(out_path, format='pdf')
    plt.close(fig)

def save_score_hist(out_path, dataset_name, ben, adv, thr_lines):
    fig, ax = plt.subplots()

    ax.hist(ben, bins=120, density=True, alpha=0.6, label="Benign", color="#2ca02c")
    ax.hist(adv, bins=120, density=True, alpha=0.6, label="Malicious", color="#d62728")

    colors = plt.get_cmap("tab10").colors
    thr_colors = ["#7f7f7f", "#1f77b4"]
    for i, (lab, thr) in enumerate(thr_lines):
        ax.axvline(
            thr,
            linestyle="--",
            linewidth=1.5,
            color=thr_colors[i % len(thr_colors)],
            label=lab,
        )
    
    if dataset_name == "L∞PGD": 
        ax.set_xlim(0, 2000)
    else:
        ax.set_xlim(0, 1000)
    ax.set_xlabel("Anomaly score")
    ax.set_ylabel("Density")
    #ax.set_title(dataset_name)
    ax.legend(ncol=2, frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, format='pdf')
    plt.close(fig)

def save_barplot_metrics(out_path: Path, dataset_name: str, rows: List[Tuple[str, Dict[str, float]]]):
    labels = [k for k, _ in rows]
    f1s = [v["f1"] for _, v in rows]
    accs = [v["acc"] for _, v in rows]

    x = np.arange(len(labels))
    width = 0.4

    plt.figure()
    plt.bar(x - width / 2, f1s, width, label="F1")
    plt.bar(x + width / 2, accs, width, label="Detection Acc")
    plt.xticks(x, labels, rotation=0)
    plt.ylim([0, 1])
    plt.title(f"Metrics on TEST: {dataset_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# -------------------------
# Model loading
# -------------------------
def import_model_def(model_def_path: str):
    import importlib.util
    p = os.path.abspath(model_def_path)
    spec = importlib.util.spec_from_file_location("vae_model_def", p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import model definition from: {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_model(model_def_path: str, ckpt_path: str, hy_layers: int, device: torch.device):
    mod = import_model_def(model_def_path)
    if not hasattr(mod, "VariationalAutoEncoder"):
        raise AttributeError("model definition must define VariationalAutoEncoder")

    model = mod.VariationalAutoEncoder(hy_layers=hy_layers).to(device)

    sd = torch.load(ckpt_path, map_location="cpu")
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


# -------------------------
# Per-dataset evaluation
# -------------------------
def evaluate_one_dataset(
    model,
    device: torch.device,
    dataset_root: Path,
    dataset_name: str,
    outdir: Path,
    batch_size: int,
    num_workers: int,
    maha_fit_max: Optional[int],
    maha_shrink: float,
    maha_diag: bool,
    val_frac: float,
    seed: int,
):
    ben_files_all = list_pt_files(dataset_root, "test_benign")
    adv_files_all = list_pt_files(dataset_root, "test_adv")

    # split each class independently
    val_ben_files, test_ben_files = split_files(ben_files_all, val_frac=val_frac, seed=seed)
    val_adv_files, test_adv_files = split_files(adv_files_all, val_frac=val_frac, seed=seed + 1)

    pin = (device.type == "cuda")
    val_ben_loader = build_loader(val_ben_files, batch_size, num_workers, pin)
    val_adv_loader = build_loader(val_adv_files, batch_size, num_workers, pin)
    test_ben_loader = build_loader(test_ben_files, batch_size, num_workers, pin)
    test_adv_loader = build_loader(test_adv_files, batch_size, num_workers, pin)

    # Mahalanobis fit on validation benign only (no test leakage)
    maha = fit_mahalanobis_on_benign_latents(
        model=model,
        device=device,
        benign_loader=val_ben_loader,
        max_samples=maha_fit_max,
        shrinkage=maha_shrink,
        use_diag=maha_diag,
    )

    # score validation
    val_ben_scores = score_loader_maha(model, device, val_ben_loader, maha)
    val_adv_scores = score_loader_maha(model, device, val_adv_loader, maha)

    y_val = np.concatenate([np.zeros_like(val_ben_scores), np.ones_like(val_adv_scores)]).astype(np.int32)
    s_val = np.concatenate([val_ben_scores, val_adv_scores]).astype(np.float64)

    # For 1% FPR threshold you want >=1000 benign validation samples
    if len(val_ben_scores) < 1000:
        raise ValueError(
            f"{dataset_name}: val benign has {len(val_ben_scores)} samples; need >=1000 for 1% FPR. "
            f"Increase --val-frac (default 0.20 assumes 5000 benign total)."
        )

    # thresholds chosen on validation
    thr_best_f1 = best_threshold_by_f1(y_val, s_val)
    thr_youden = threshold_by_youden_j(y_val, s_val)
    thr_1 = threshold_at_fpr(val_ben_scores, 0.01)
    thr_5 = threshold_at_fpr(val_ben_scores, 0.05)
    thr_10 = threshold_at_fpr(val_ben_scores, 0.10)

    # score test
    test_ben_scores = score_loader_maha(model, device, test_ben_loader, maha)
    test_adv_scores = score_loader_maha(model, device, test_adv_loader, maha)
    
    y_test = np.concatenate([np.zeros_like(test_ben_scores), np.ones_like(test_adv_scores)]).astype(np.int32)
    s_test = np.concatenate([test_ben_scores, test_adv_scores]).astype(np.float64)

    auroc_test = float(roc_auc_score(y_test, s_test)) if len(np.unique(y_test)) == 2 else float("nan")
    fpr_curve, tpr_curve, _ = roc_curve(y_test, s_test)

    def pack(thr: float) -> Dict[str, Any]:
        return dict(
            thr=float(thr),
            val={**compute_metrics_at_threshold(y_val, s_val, thr),
                 **realized_rates(val_ben_scores, val_adv_scores, thr)},
            test={**compute_metrics_at_threshold(y_test, s_test, thr),
                  **realized_rates(test_ben_scores, test_adv_scores, thr)},
        )

    res = dict(
        dataset=dataset_name,
        root=str(dataset_root),
        split=dict(val_frac=float(val_frac), seed=int(seed)),
        n=dict(
            val_ben=int(len(val_ben_scores)),
            val_adv=int(len(val_adv_scores)),
            test_ben=int(len(test_ben_scores)),
            test_adv=int(len(test_adv_scores)),
        ),
        auroc_test=float(auroc_test),
        thresholds=dict(
            best_f1={"select_on": "val_max_f1", **pack(thr_best_f1)},
            youden_j={"select_on": "val_youden_j", **pack(thr_youden)},
            fpr_1={"select_on": "val_fpr_1%", **pack(thr_1)},
            fpr_5={"select_on": "val_fpr_5%", **pack(thr_5)},
            fpr_10={"select_on": "val_fpr_10%", **pack(thr_10)},
        ),
    )

    # plots per dataset
    plots_dir = outdir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    np.save(outdir / f"{dataset_name}_y_test", y_test)
    np.save(outdir / f"{dataset_name}_s_test", s_test)
    save_roc_plot(plots_dir / f"roc_{dataset_name}.png", dataset_name, y_test, s_test)

    thr_lines = [
        ("best", thr_best_f1),
        #("youden_j", thr_youden),
        #("FPR1%", thr_1),
        #("FPR5%", thr_5),
        ("FPR10%", thr_10),
    ]
    save_score_hist(
        plots_dir / f"hist_test_{dataset_name}.pdf",
        dataset_name,
        test_ben_scores,
        test_adv_scores,
        thr_lines=thr_lines,
    )

    save_barplot_metrics(
        plots_dir / f"bars_test_{dataset_name}.png",
        dataset_name,
        [
            ("best", res["thresholds"]["best_f1"]["test"]),
            #("youden_j", res["thresholds"]["youden_j"]["test"]),
            #("fpr_1%", res["thresholds"]["fpr_1"]["test"]),
            #("fpr_5%", res["thresholds"]["fpr_5"]["test"]),
            ("fpr_10%", res["thresholds"]["fpr_10"]["test"]),
        ],
    )

    # save scores
    np.save(outdir / f"scores_{dataset_name}_val_benign.npy", val_ben_scores.astype(np.float32))
    np.save(outdir / f"scores_{dataset_name}_val_adv.npy", val_adv_scores.astype(np.float32))
    np.save(outdir / f"scores_{dataset_name}_test_benign.npy", test_ben_scores.astype(np.float32))
    np.save(outdir / f"scores_{dataset_name}_test_adv.npy", test_adv_scores.astype(np.float32))

    # return ROC curve for global plot
    roc_pack = (dataset_name, fpr_curve, tpr_curve, float(auroc_test))
    return res, roc_pack


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-def", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--hy-layers", type=int, default=3)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--outdir", type=str, default="eval_out")

    ap.add_argument("--val-frac", type=float, default=0.20, help="0.20 -> ~1000 benign in val if total=5000")
    ap.add_argument("--seed", type=int, default=1337)

    ap.add_argument("--maha-fit-max", type=int, default=20000)
    ap.add_argument("--maha-shrink", type=float, default=0.05)
    ap.add_argument("--maha-diag", action="store_true")

    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "plots").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = load_model(args.model_def, args.ckpt, args.hy_layers, device)

    results = []
    roc_curves = []

    dset_names = {
            "filterbanks_bn": "BadNets",
            "filterbanks_linfpgd": "L∞PGD",
            "filterbanks_fgsm": "FGSM",
            "filterbanks_imc": "IMC",
            "filterbanks_trojannn": "TrojanNN",
            "filterbanks_cw": "CW",
            "filterbanks_trojan_cifar10": "BadNets",
            "filterbanks_adv_linfpgd_cifar10": "L∞PGD",
            }

    for d in args.datasets:
        root = Path(d)
        name = dset_names[root.name]
        res, roc_pack = evaluate_one_dataset(
            model=model,
            device=device,
            dataset_root=root,
            dataset_name=name,
            outdir=outdir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            maha_fit_max=args.maha_fit_max,
            maha_shrink=args.maha_shrink,
            maha_diag=bool(args.maha_diag),
            val_frac=args.val_frac,
            seed=args.seed,
        )
        results.append(res)
        roc_curves.append(roc_pack)

    # global ROC plot
    save_roc_all_datasets(outdir / "plots" / "roc_all_datasets.pdf", roc_curves)

    # JSON
    with open(outdir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # compact CSV: TEST metrics (thresholds chosen on VAL)
    csv_path = outdir / "results.csv"
    with open(csv_path, "w") as f:
        f.write(
            "dataset,auroc_test,thr_kind,thr,"
            "test_f1,test_acc,test_prec,test_rec,test_fpr,test_tpr,"
            "val_f1,val_acc,val_fpr,val_tpr\n"
        )
        for r in results:
            for kind in ["best_f1", "youden_j", "fpr_1", "fpr_5", "fpr_10"]:
                t = r["thresholds"][kind]
                te = t["test"]
                va = t["val"]
                f.write(
                    f"{r['dataset']},{r['auroc_test']:.6f},{kind},{t['thr']:.6e},"
                    f"{te['f1']:.6f},{te['acc']:.6f},{te['prec']:.6f},{te['rec']:.6f},{te['fpr']:.6f},{te['tpr']:.6f},"
                    f"{va['f1']:.6f},{va['acc']:.6f},{va['fpr']:.6f},{va['tpr']:.6f}\n"
                )

    # minimal console summary
    for r in results:
        b = r["thresholds"]["best_f1"]["test"]
        j = r["thresholds"]["youden_j"]["test"]
        print(
            f"{r['dataset']}: AUROC(test)={r['auroc_test']:.4f} | "
            f"best_f1 -> F1={b['f1']:.4f} acc={b['acc']:.4f} (FPR={b['fpr']:.3f}) | "
            f"youden_j -> F1={j['f1']:.4f} acc={j['acc']:.4f} (FPR={j['fpr']:.3f})"
        )

if __name__ == "__main__":
    main()

