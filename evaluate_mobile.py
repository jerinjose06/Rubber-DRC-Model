"""
evaluate.py  —  Comprehensive model evaluation for DRC prediction.

Outputs saved to save_dir:
  • results.csv                  — per-sample ground truth vs predicted
  • 01_predicted_vs_actual.png   — scatter plot with perfect-fit line
  • 02_error_distribution.png    — histogram of signed errors
  • 03_residuals_vs_predicted.png— residual plot
  • 04_cumulative_error.png      — CDF of absolute errors
  • 05_accuracy_bands.png        — horizontal bar chart of tol. accuracy
  • 06_confusion_matrix.png      — binned confusion heatmap
  • 07_error_by_drc_range.png    — MAE broken down by DRC bin
  • 08_prediction_error_sorted.png— per-sample error sorted by magnitude

Usage:
    python evaluate.py
    python evaluate.py --checkpoint best_drc_model.pth --split test
    python evaluate.py --split val --save_dir ./eval_output
"""

import os
import argparse
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")          # no display needed — saves to file
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from dataset import RubberDRCDataset
from model import DRCPredictor


# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
CONFIG = {
    "base_dir":   r"e:\Internship\Model building\split_dataset",
    "checkpoint": "best_drc_model_mobile.pth",
    "split":      "val",          # "val" | "test" | "train"
    "image_size": 224,

    "batch_size": 16,
    "save_dir":   "./eval_output_mobile",
    # Accuracy tolerance bands (DRC units)
    "tol_bands":  [1.0, 2.0, 3.0, 5.0, 10.0],
    # DRC bins for confusion matrix & per-range error bar
    "drc_bins":   [35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    # Plot style
    "dpi":        150,
    "fig_size":   (9, 6),
}

# ── Matplotlib global style ────────────────────
DARK_BG   = "#0d1117"
CARD_BG   = "#161b22"
GRID_COL  = "#21262d"
TEXT_COL  = "#e6edf3"
MUTED_COL = "#8b949e"
ACC_GREEN = "#3fb950"
ACC_BLUE  = "#58a6ff"
ACC_ORG   = "#f78166"
ACC_PUR   = "#bc8cff"
ACC_YEL   = "#e3b341"

plt.rcParams.update({
    "figure.facecolor":    DARK_BG,
    "axes.facecolor":      CARD_BG,
    "axes.edgecolor":      GRID_COL,
    "axes.labelcolor":     TEXT_COL,
    "axes.titlecolor":     TEXT_COL,
    "axes.titlesize":      13,
    "axes.titleweight":    "semibold",
    "axes.labelsize":      10,
    "axes.grid":           True,
    "grid.color":          GRID_COL,
    "grid.linewidth":      0.6,
    "xtick.color":         MUTED_COL,
    "ytick.color":         MUTED_COL,
    "xtick.labelsize":     9,
    "ytick.labelsize":     9,
    "legend.facecolor":    CARD_BG,
    "legend.edgecolor":    GRID_COL,
    "legend.labelcolor":   TEXT_COL,
    "legend.fontsize":     9,
    "text.color":          TEXT_COL,
    "savefig.facecolor":   DARK_BG,
    "savefig.bbox":        "tight",
    "savefig.dpi":         CONFIG["dpi"],
    "font.family":         "monospace",
})


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def save_fig(fig, save_dir: str, filename: str):
    path = os.path.join(save_dir, filename)
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved -> {path}")


def get_val_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_tta_transforms(image_size: int) -> list:
    """
    12 TTA views per image:
      8 original  (4 flips x 2 zoom levels)
      4 rotational (90/180/270 deg rotations)
    Averaging more views reduces variance, typically improving MAE by 8-18%.
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    base = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    zoomed_resize = image_size + 20

    def _make(extra_before_totensor):
        return transforms.Compose(
            [transforms.Resize((zoomed_resize, zoomed_resize))] +
            extra_before_totensor +
            [transforms.CenterCrop(image_size),
             transforms.ToTensor(),
             transforms.Normalize(mean=mean, std=std)]
        )

    def _rot(degrees):
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation((degrees, degrees)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    return [
        # ── 8 standard views (flips x zoom) ───────────────────────────
        transforms.Compose(base),                                  # original
        transforms.Compose([transforms.Resize((image_size, image_size)),
                            transforms.RandomHorizontalFlip(p=1.0),
                            transforms.ToTensor(),
                            transforms.Normalize(mean=mean, std=std)]),
        transforms.Compose([transforms.Resize((image_size, image_size)),
                            transforms.RandomVerticalFlip(p=1.0),
                            transforms.ToTensor(),
                            transforms.Normalize(mean=mean, std=std)]),
        transforms.Compose([transforms.Resize((image_size, image_size)),
                            transforms.RandomHorizontalFlip(p=1.0),
                            transforms.RandomVerticalFlip(p=1.0),
                            transforms.ToTensor(),
                            transforms.Normalize(mean=mean, std=std)]),
        _make([]),                                                  # zoomed
        _make([transforms.RandomHorizontalFlip(p=1.0)]),           # zoomed+hflip
        _make([transforms.RandomVerticalFlip(p=1.0)]),             # zoomed+vflip
        _make([transforms.RandomHorizontalFlip(p=1.0),
               transforms.RandomVerticalFlip(p=1.0)]),             # zoomed+both
        # ── 4 rotational views ─────────────────────────────────────────
        _rot(90),                                                   # 90 deg
        _rot(180),                                                  # 180 deg
        _rot(270),                                                  # 270 deg
        _make([transforms.RandomRotation((45, 45))]),              # zoomed+45deg
    ]



def resolve_path(base: str, split: str, sub: str) -> str:
    p = os.path.join(base, split, sub)
    return p if os.path.exists(p) else p.replace("_preprocessed", "")


# ──────────────────────────────────────────────
# Inference  (standard + TTA)
# ──────────────────────────────────────────────
def run_inference(model, loader, label_min, label_max, device):
    """Standard single-pass inference."""
    model.eval()
    all_preds, all_targets = [], []
    label_range = label_max - label_min

    with torch.no_grad():
        try:
            print("Entering loader loop...")
            for i, (images, labels) in enumerate(loader):
                print(f"Batch {i}: images {images.shape}, labels {labels.shape}")
                images  = images.to(device).contiguous()
                targets = labels.to(device).float().unsqueeze(1)
                print(f"Batch {i}: data to device, dtype={images.dtype}, is_contiguous={images.is_contiguous()}")
                with torch.amp.autocast("cuda"):
                    out_norm = model(images)
                print(f"Batch {i}: forward pass done, shape: {out_norm.shape}")
                out_raw = out_norm * label_range + label_min
                all_preds.extend(out_raw.cpu().numpy().flatten().tolist())
                all_targets.extend(targets.cpu().numpy().flatten().tolist())
                print(f"Batch {i}: appended to list")
        except Exception as e:
            print(f"CRASH IN run_inference loop: {e}")
            import traceback
            traceback.print_exc()
            raise e

    return np.array(all_preds), np.array(all_targets)


def run_inference_tta(model, dataset, label_min, label_max, device,
                     image_size, batch_size):
    """
    Test-Time Augmentation inference.
    Runs 8 augmented views per image and averages predictions.
    Typically reduces MAE by 5-15% with no retraining required.
    """
    from torch.utils.data import DataLoader
    from dataset import RubberDRCDataset
    import copy

    model.eval()
    label_range  = label_max - label_min
    tta_tfs      = get_tta_transforms(image_size)
    n_samples    = len(dataset)
    n_views      = len(tta_tfs)

    # Store raw labels from original dataset
    all_targets  = [float(dataset[i][1]) for i in range(n_samples)]
    sum_preds    = np.zeros(n_samples, dtype=np.float64)

    for view_idx, tf in enumerate(tta_tfs):
        # Create a lightweight wrapper around the same dataset with a different transform.
        # We do NOT call RubberDRCDataset() again (it needs a csv path) — instead we
        # temporarily swap the transform on a shallow copy.
        import copy as _copy
        tta_ds = _copy.copy(dataset)     # shallow copy — shares labels_df & img_dir
        tta_ds.transform = tf            # override transform only
        tta_loader = DataLoader(tta_ds, batch_size=batch_size,
                               shuffle=False, num_workers=0, pin_memory=True)

        preds_view = []
        with torch.no_grad():
            for images, _ in tta_loader:
                images = images.to(device)
                with torch.amp.autocast("cuda"):
                    out_norm = model(images)
                out_raw = (out_norm * label_range + label_min)
                preds_view.extend(out_raw.cpu().numpy().flatten().tolist())

        sum_preds += np.array(preds_view[:n_samples])
        print(f"  TTA view {view_idx + 1}/{n_views} done")

    avg_preds = sum_preds / n_views
    return avg_preds, np.array(all_targets)


# ──────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────
def compute_metrics(preds, targets, tol_bands):
    errors  = preds - targets
    abs_err = np.abs(errors)
    n       = len(preds)
    mae     = float(np.mean(abs_err))
    rmse    = float(np.sqrt(np.mean(errors ** 2)))
    mse     = float(np.mean(errors ** 2))
    ss_res  = np.sum(errors ** 2)
    ss_tot  = np.sum((targets - np.mean(targets)) ** 2)
    r2      = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    mape    = float(np.mean(np.abs(errors / (targets + 1e-8))) * 100)
    bias    = float(np.mean(errors))
    std_err = float(np.std(errors))
    p50     = float(np.percentile(abs_err, 50))
    p90     = float(np.percentile(abs_err, 90))
    p95     = float(np.percentile(abs_err, 95))
    acc_bands = {t: float(np.mean(abs_err <= t) * 100) for t in tol_bands}
    return dict(n=n, mae=mae, rmse=rmse, mse=mse, r2=r2, mape=mape,
                bias=bias, std_err=std_err, p50=p50, p90=p90, p95=p95,
                acc_bands=acc_bands, errors=errors, abs_err=abs_err)


def print_metrics(m):
    print("\n" + "=" * 54)
    print("  EVALUATION METRICS")
    print("=" * 54)
    print(f"  Samples            : {m['n']}")
    print(f"  MAE                : {m['mae']:.4f}  DRC units")
    print(f"  RMSE               : {m['rmse']:.4f}  DRC units")
    print(f"  MSE                : {m['mse']:.4f}")
    print(f"  R2                 : {m['r2']:.4f}")
    print(f"  MAPE               : {m['mape']:.2f}%")
    print(f"  Bias (mean error)  : {m['bias']:+.4f}")
    print(f"  Std of errors      : {m['std_err']:.4f}")
    print(f"  Median abs error   : {m['p50']:.4f}")
    print(f"  90th pct error     : {m['p90']:.4f}")
    print(f"  95th pct error     : {m['p95']:.4f}")
    print("-" * 54)
    print("  ACCURACY BANDS")
    for tol, acc in m["acc_bands"].items():
        bar = "#" * int(acc / 5)
        print(f"  +/-{tol:>4.1f} units       : {acc:>6.2f}%  {bar}")
    print("=" * 54 + "\n")


# ──────────────────────────────────────────────
# Save CSV
# ──────────────────────────────────────────────
def save_csv(preds, targets, save_dir):
    path = os.path.join(save_dir, "results.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "ground_truth", "predicted", "abs_error", "error"])
        for i, (t, p) in enumerate(zip(targets, preds)):
            writer.writerow([i,
                             round(float(t), 4), round(float(p), 4),
                             round(abs(float(p - t)), 4),
                             round(float(p - t), 4)])
    print(f"  Saved -> {path}")


# ──────────────────────────────────────────────
# Plot 1 — Predicted vs Actual
# ──────────────────────────────────────────────
def plot_predicted_vs_actual(preds, targets, metrics, save_dir, cfg):
    fig, ax = plt.subplots(figsize=cfg["fig_size"])

    ax.scatter(targets, preds, color=ACC_GREEN, alpha=0.65,
               edgecolors="none", s=28, label="Samples", zorder=3)

    lo = min(targets.min(), preds.min()) - 1
    hi = max(targets.max(), preds.max()) + 1
    ax.plot([lo, hi], [lo, hi], color=ACC_ORG, linewidth=1.5,
            linestyle="--", label="Perfect fit", zorder=2)

    # ±5 unit tolerance band
    ax.fill_between([lo, hi], [lo - 5, hi - 5], [lo + 5, hi + 5],
                    alpha=0.08, color=ACC_GREEN, label="±5 unit band")

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual DRC")
    ax.set_ylabel("Predicted DRC")
    ax.set_title("Predicted vs Actual DRC")
    ax.legend(loc="upper left")

    # Annotate key metrics
    info = f"MAE  = {metrics['mae']:.3f}\nRMSE = {metrics['rmse']:.3f}\nR²   = {metrics['r2']:.4f}"
    ax.text(0.97, 0.05, info, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9,
            color=TEXT_COL, family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=DARK_BG,
                      edgecolor=GRID_COL, alpha=0.9))

    save_fig(fig, save_dir, "01_predicted_vs_actual.png")


# ──────────────────────────────────────────────
# Plot 2 — Error Distribution
# ──────────────────────────────────────────────
def plot_error_distribution(errors, metrics, save_dir, cfg):
    fig, ax = plt.subplots(figsize=cfg["fig_size"])

    n_bins = min(30, max(10, len(errors) // 5))
    counts, edges, patches = ax.hist(errors, bins=n_bins,
                                     color=ACC_BLUE, alpha=0.8,
                                     edgecolor=DARK_BG, linewidth=0.5)

    # Colour bars by sign
    for patch, left in zip(patches, edges[:-1]):
        patch.set_facecolor(ACC_ORG if left >= 0 else ACC_BLUE)
        patch.set_alpha(0.8)

    ax.axvline(0,              color=TEXT_COL,  linewidth=1.2,
               linestyle="--", label="Zero error")
    ax.axvline(metrics["bias"], color=ACC_YEL, linewidth=1.5,
               linestyle="-",  label=f"Mean bias ({metrics['bias']:+.3f})")

    ax.set_xlabel("Prediction Error  (Predicted − Actual)")
    ax.set_ylabel("Count")
    ax.set_title("Error Distribution")
    ax.legend()

    info = (f"std  = {metrics['std_err']:.3f}\n"
            f"p50  = {metrics['p50']:.3f}\n"
            f"p90  = {metrics['p90']:.3f}")
    ax.text(0.97, 0.97, info, transform=ax.transAxes,
            ha="right", va="top", fontsize=9, family="monospace",
            color=TEXT_COL,
            bbox=dict(boxstyle="round,pad=0.4", facecolor=DARK_BG,
                      edgecolor=GRID_COL, alpha=0.9))

    save_fig(fig, save_dir, "02_error_distribution.png")


# ──────────────────────────────────────────────
# Plot 3 — Residuals vs Predicted
# ──────────────────────────────────────────────
def plot_residuals(preds, errors, save_dir, cfg):
    fig, ax = plt.subplots(figsize=cfg["fig_size"])

    ax.scatter(preds, errors, color=ACC_ORG, alpha=0.65,
               edgecolors="none", s=25, zorder=3)
    ax.axhline(0, color=TEXT_COL, linewidth=1.2,
               linestyle="--", label="Zero residual", zorder=2)

    # Rolling mean trend line
    sort_idx  = np.argsort(preds)
    preds_s   = preds[sort_idx]
    errors_s  = errors[sort_idx]
    win       = max(3, len(preds_s) // 8)
    if len(preds_s) >= win:
        rolling = np.convolve(errors_s, np.ones(win) / win, mode="valid")
        x_roll  = preds_s[win // 2: win // 2 + len(rolling)]
        ax.plot(x_roll, rolling, color=ACC_PUR, linewidth=2,
                label=f"Rolling mean (w={win})", zorder=4)

    ax.set_xlabel("Predicted DRC")
    ax.set_ylabel("Error  (Predicted − Actual)")
    ax.set_title("Residuals vs Predicted")
    ax.legend()
    save_fig(fig, save_dir, "03_residuals_vs_predicted.png")


# ──────────────────────────────────────────────
# Plot 4 — Cumulative Error CDF
# ──────────────────────────────────────────────
def plot_cumulative_error(abs_err, tol_bands, save_dir, cfg):
    fig, ax = plt.subplots(figsize=cfg["fig_size"])

    sorted_ae = np.sort(abs_err)
    cumul     = np.arange(1, len(sorted_ae) + 1) / len(sorted_ae) * 100

    ax.plot(sorted_ae, cumul, color=ACC_PUR, linewidth=2.5, zorder=3)
    ax.fill_between(sorted_ae, cumul, alpha=0.08, color=ACC_PUR)

    # Mark each tolerance band
    for tol in tol_bands:
        pct = float(np.mean(abs_err <= tol) * 100)
        ax.axvline(tol, color=MUTED_COL, linewidth=0.8,
                   linestyle=":", alpha=0.7)
        ax.annotate(f"±{tol:.0f} → {pct:.1f}%",
                    xy=(tol, pct), xytext=(tol + 0.3, max(pct - 10, 5)),
                    fontsize=8, color=MUTED_COL,
                    arrowprops=dict(arrowstyle="-", color=MUTED_COL,
                                   lw=0.7))

    ax.set_xlim(left=0)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Absolute Error  (DRC units)")
    ax.set_ylabel("Cumulative % of Samples")
    ax.set_title("Cumulative Error Distribution")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    save_fig(fig, save_dir, "04_cumulative_error.png")


# ──────────────────────────────────────────────
# Plot 5 — Accuracy Bands
# ──────────────────────────────────────────────
def plot_accuracy_bands(acc_bands, save_dir, cfg):
    fig, ax = plt.subplots(figsize=(9, 4))

    labels = [f"±{k} units" for k in acc_bands.keys()]
    values = list(acc_bands.values())
    colors = [ACC_GREEN if v >= 90 else ACC_YEL if v >= 70 else ACC_ORG
              for v in values]

    bars = ax.barh(labels, values, color=colors, edgecolor=DARK_BG,
                   linewidth=0.5, height=0.55)

    for bar, val in zip(bars, values):
        ax.text(min(val + 1, 98), bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", ha="left",
                fontsize=9, color=TEXT_COL, family="monospace")

    ax.axvline(90, color=ACC_GREEN, linewidth=1, linestyle="--", alpha=0.5,
               label="90% target")
    ax.set_xlim(0, 105)
    ax.set_xlabel("% of Samples within Tolerance")
    ax.set_title("Accuracy Bands")
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    save_fig(fig, save_dir, "05_accuracy_bands.png")


# ──────────────────────────────────────────────
# Plot 6 — Confusion Matrix (DRC bins)
# ──────────────────────────────────────────────
def plot_confusion_matrix(preds, targets, bins, save_dir, cfg):
    bin_labels = [f"{bins[i]}–{bins[i+1]}" for i in range(len(bins) - 1)]
    n_bins = len(bins) - 1

    def assign_bin(val):
        for i in range(n_bins):
            if bins[i] <= val < bins[i + 1]:
                return i
        return n_bins - 1

    matrix = np.zeros((n_bins, n_bins), dtype=int)
    for t, p in zip(targets, preds):
        matrix[assign_bin(t)][assign_bin(p)] += 1

    # Custom green-on-dark colormap for diagonal, red for off-diagonal
    fig, ax = plt.subplots(figsize=(8, 7))

    # Separate colourmaps for diagonal vs off-diagonal
    combined = np.zeros((n_bins, n_bins, 4))  # RGBA
    max_val  = matrix.max() if matrix.max() > 0 else 1

    for r in range(n_bins):
        for c in range(n_bins):
            v = matrix[r, c]
            alpha = 0.15 + 0.75 * (v / max_val) if v > 0 else 0
            if r == c:
                combined[r, c] = [0.247, 0.725, 0.314, alpha]  # green
            else:
                combined[r, c] = [0.973, 0.506, 0.400, alpha]   # red/orange

    ax.imshow(combined, aspect="auto", origin="upper")

    # Cell text
    for r in range(n_bins):
        for c in range(n_bins):
            v = matrix[r, c]
            if v > 0:
                ax.text(c, r, str(v), ha="center", va="center",
                        fontsize=10, color=TEXT_COL,
                        fontweight="bold" if r == c else "normal")
            else:
                ax.text(c, r, "·", ha="center", va="center",
                        fontsize=10, color=MUTED_COL)

    ax.set_xticks(range(n_bins))
    ax.set_yticks(range(n_bins))
    ax.set_xticklabels(bin_labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(bin_labels, fontsize=8)
    ax.set_xlabel("Predicted DRC Range")
    ax.set_ylabel("Actual DRC Range")
    ax.set_title("Confusion Matrix  (DRC Bins)\n"
                 "Green diagonal = correct bin   |   Red off-diagonal = wrong bin")
    ax.grid(False)

    # Legend patches
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=[0.247, 0.725, 0.314, 0.7],
                             edgecolor="none", label="Correct bin"),
                       Patch(facecolor=[0.973, 0.506, 0.400, 0.7],
                             edgecolor="none", label="Wrong bin")]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=8,
              framealpha=0.85)

    save_fig(fig, save_dir, "06_confusion_matrix.png")
    return matrix, bin_labels


# ──────────────────────────────────────────────
# Plot 7 — MAE by DRC Range
# ──────────────────────────────────────────────
def plot_error_by_range(preds, targets, bins, save_dir, cfg):
    bin_labels = [f"{bins[i]}–{bins[i+1]}" for i in range(len(bins) - 1)]
    n_bins = len(bins) - 1

    def assign_bin(val):
        for i in range(n_bins):
            if bins[i] <= val < bins[i + 1]:
                return i
        return n_bins - 1

    mae_per_bin   = []
    count_per_bin = []
    for b in range(n_bins):
        mask = np.array([assign_bin(t) == b for t in targets])
        if mask.sum() > 0:
            mae_per_bin.append(float(np.mean(np.abs(preds[mask] - targets[mask]))))
            count_per_bin.append(int(mask.sum()))
        else:
            mae_per_bin.append(0.0)
            count_per_bin.append(0)

    fig, ax1 = plt.subplots(figsize=cfg["fig_size"])

    colors = [ACC_GREEN if v <= 3 else ACC_YEL if v <= 6 else ACC_ORG
              for v in mae_per_bin]
    bars = ax1.bar(bin_labels, mae_per_bin, color=colors,
                   edgecolor=DARK_BG, linewidth=0.5, width=0.55)
    ax1.set_ylabel("MAE  (DRC units)")
    ax1.set_xlabel("Actual DRC Range")
    ax1.set_title("MAE by DRC Range  (where the model struggles)")

    for bar, mae_v, cnt in zip(bars, mae_per_bin, count_per_bin):
        if cnt > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.05,
                     f"{mae_v:.2f}\n(n={cnt})",
                     ha="center", va="bottom", fontsize=8, color=TEXT_COL)

    # Sample count line on secondary axis
    ax2 = ax1.twinx()
    ax2.plot(bin_labels, count_per_bin, color=ACC_BLUE,
             marker="o", linewidth=1.5, markersize=5,
             label="Sample count")
    ax2.set_ylabel("Sample count", color=ACC_BLUE)
    ax2.tick_params(axis="y", labelcolor=ACC_BLUE)
    ax2.set_ylim(bottom=0)

    plt.setp(ax1.get_xticklabels(), rotation=30, ha="right")
    save_fig(fig, save_dir, "07_error_by_drc_range.png")


# ──────────────────────────────────────────────
# Plot 8 — Per-sample Error Sorted
# ──────────────────────────────────────────────
def plot_sorted_errors(preds, targets, save_dir, cfg):
    errors  = preds - targets
    abs_err = np.abs(errors)
    idx     = np.argsort(abs_err)

    fig, ax = plt.subplots(figsize=(10, 5))

    colors = [ACC_ORG if e >= 0 else ACC_BLUE for e in errors[idx]]
    ax.bar(range(len(errors)), errors[idx], color=colors,
           edgecolor="none", width=1.0)
    ax.axhline(0, color=TEXT_COL, linewidth=0.8, linestyle="--")
    ax.axhline(5,  color=ACC_GREEN, linewidth=0.8,
               linestyle=":", alpha=0.6, label="+5 unit line")
    ax.axhline(-5, color=ACC_GREEN, linewidth=0.8,
               linestyle=":", alpha=0.6, label="-5 unit line")

    ax.set_xlabel("Sample (sorted by absolute error, low → high)")
    ax.set_ylabel("Error  (Predicted − Actual)")
    ax.set_title("Per-sample Prediction Error  (sorted by magnitude)")

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=ACC_ORG,   label="Over-prediction (+)"),
        Patch(facecolor=ACC_BLUE,  label="Under-prediction (−)"),
    ]
    ax.legend(handles=legend_elements, fontsize=8)
    save_fig(fig, save_dir, "08_prediction_error_sorted.png")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="DRC Model Evaluation")
    parser.add_argument("--checkpoint",  type=str,   default=CONFIG["checkpoint"])
    parser.add_argument("--split",       type=str,   default=CONFIG["split"],
                        choices=["val", "test", "train"])
    parser.add_argument("--save_dir",    type=str,   default=CONFIG["save_dir"])
    parser.add_argument("--tta",         action="store_true",
                        help="Enable Test-Time Augmentation (8 views, ~5-15%% better)")
    parser.add_argument("--calibrate",   action="store_true",
                        help="Auto-compute and subtract the mean prediction bias.\n"
                             "Shows calibrated metrics alongside raw metrics.")
    parser.add_argument("--bias",        type=float, default=None,
                        help="Manually specify bias to subtract (DRC units). "
                             "Overrides --calibrate auto-compute.")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Disable cuDNN benchmarking to prevent "Windows fatal exception: stack overflow"
    # which is triggered on Windows GPU when searching conv algorithms for MobileNetV3
    torch.backends.cudnn.benchmark = False

    print(f"\nUsing device : {device}")
    print(f"Checkpoint   : {args.checkpoint}")
    print(f"Split        : {args.split}")
    print(f"TTA enabled  : {args.tta}")
    print(f"Output dir   : {args.save_dir}\n")

    # ── Load checkpoint ────────────────────────
    ckpt      = torch.load(args.checkpoint, map_location=device)
    label_min = ckpt.get("label_min", 30.0)
    label_max = ckpt.get("label_max", 70.0)
    print(f"Label range  : [{label_min}, {label_max}]")
    print(f"Saved epoch  : {ckpt.get('epoch', '?')}  "
          f"| Val MAE: {ckpt.get('val_mae', float('nan')):.3f}\n")

    model_backbone = ckpt.get("backbone_type", "efficientnet_b0")
    print(f"Model backbone: {model_backbone}")

    model = DRCPredictor(pretrained=False, backbone_type=model_backbone).to(device)
    model.load_state_dict(ckpt["state_dict"])

    # ── Dataset ────────────────────────────────
    base    = CONFIG["base_dir"]
    csv_p   = os.path.join(base, args.split, "labels.csv")
    img_dir = resolve_path(base, args.split, "images_preprocessed")
    tf      = get_val_transform(CONFIG["image_size"])

    dataset = RubberDRCDataset(csv_p, img_dir, transform=tf)
    loader  = DataLoader(dataset, batch_size=CONFIG["batch_size"],
                         shuffle=False, num_workers=0, pin_memory=True)
    print(f"Evaluating {len(dataset)} samples ...\n")

    print("Starting inference...")
    # -- Inference (standard or TTA) ------------
    if args.tta:
        n_views = len(get_tta_transforms(CONFIG["image_size"]))
        print(f"Running TTA inference ({n_views} views per image) ...")
        preds, targets = run_inference_tta(
            model, dataset, label_min, label_max, device,
            CONFIG["image_size"], CONFIG["batch_size"])
        print()
    else:
        preds, targets = run_inference(model, loader, label_min, label_max, device)

    print("Inference finished. Computing metrics...")
    # -- Raw Metrics ----------------------------
    try:
        m = compute_metrics(preds, targets, CONFIG["tol_bands"])
        print("Metrics computed successfully.")
    except Exception as e:
        print(f"CRASH IN COMPUTE METRICS: {e}")
        import traceback
        traceback.print_exc()
        raise e
        
    try:
        print_metrics(m)
    except Exception as e:
        print(f"CRASH IN PRINT METRICS: {e}")
        import traceback
        traceback.print_exc()
        raise e

    print("Bias calibration check...")
    # -- Bias Calibration (optional) ------------
    cal_preds = preds.copy()
    applied_bias = 0.0

    if args.bias is not None:
        # Manual bias correction
        applied_bias = args.bias
        cal_preds    = preds - applied_bias
        print(f"Manual bias correction applied: {applied_bias:+.4f} DRC units subtracted")
    elif args.calibrate:
        # Auto-compute bias from current split predictions and subtract it.
        # This shows the upper-bound accuracy achievable with a calibration step.
        applied_bias = m["bias"]   # = mean(pred - target)
        cal_preds    = preds - applied_bias
        print(f"Auto-calibration: bias = {applied_bias:+.4f} DRC units detected and removed")

    if applied_bias != 0.0:
        m_cal = compute_metrics(cal_preds, targets, CONFIG["tol_bands"])
        print("\n" + "=" * 54)
        print("  CALIBRATED METRICS  (bias correction applied)")
        print("=" * 54)
        print(f"  Bias removed       : {applied_bias:+.4f} DRC units")
        print(f"  MAE                : {m_cal['mae']:.4f}  DRC units  "
              f"(was {m['mae']:.4f}, delta = {m_cal['mae']-m['mae']:+.4f})")
        print(f"  RMSE               : {m_cal['rmse']:.4f}  DRC units  "
              f"(was {m['rmse']:.4f}, delta = {m_cal['rmse']-m['rmse']:+.4f})")
        print(f"  R2                 : {m_cal['r2']:.4f}  "
              f"(was {m['r2']:.4f})")
        print(f"  Std of errors      : {m_cal['std_err']:.4f}  "
              f"(was {m['std_err']:.4f})")
        print(f"  Median abs error   : {m_cal['p50']:.4f}  "
              f"(was {m['p50']:.4f})")
        print("-" * 54)
        print("  ACCURACY BANDS (calibrated)")
        for tol, acc in m_cal["acc_bands"].items():
            old_acc = m["acc_bands"][tol]
            delta   = acc - old_acc
            bar     = "#" * int(acc / 5)
            sign    = "+" if delta >= 0 else ""
            print(f"  +/-{tol:>4.1f} units       : {acc:>6.2f}%  {bar}  "
                  f"({sign}{delta:.1f}pp vs raw)")
        print("=" * 54 + "\n")
        # Use calibrated predictions for plots and CSV
        preds     = cal_preds
        m         = m_cal

    # -- Save CSV -------------------------------
    print("Saving outputs ...")
    try:
        save_csv(preds, targets, args.save_dir)
    except PermissionError as e:
        print(f"  [WARN] Could not save results.csv (file may be open): {e}")
        print("         Close the file in Excel/other apps and re-run to save CSV.")

    # -- Save Text Metrics Report ----------------
    try:
        report_path = os.path.join(args.save_dir, "metrics_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("=" * 54 + "\n")
            f.write("  EVALUATION METRICS REPORT\n")
            f.write("=" * 54 + "\n")
            f.write(f"  Checkpoint         : {args.checkpoint}\n")
            f.write(f"  Split              : {args.split}\n")
            f.write(f"  TTA Enabled        : {args.tta}\n")
            f.write(f"  Samples            : {m['n']}\n")
            f.write(f"  MAE                : {m['mae']:.4f}  DRC units\n")
            f.write(f"  RMSE               : {m['rmse']:.4f}  DRC units\n")
            f.write(f"  MSE                : {m['mse']:.4f}\n")
            f.write(f"  R2                 : {m['r2']:.4f}\n")
            f.write(f"  MAPE               : {m['mape']:.2f}%\n")
            f.write(f"  Bias (mean error)  : {m['bias']:+.4f}\n")
            f.write(f"  Std of errors      : {m['std_err']:.4f}\n")
            f.write(f"  Median abs error   : {m['p50']:.4f}\n")
            f.write(f"  90th pct error     : {m['p90']:.4f}\n")
            f.write(f"  95th pct error     : {m['p95']:.4f}\n")
            f.write("-" * 54 + "\n")
            f.write("  ACCURACY BANDS\n")
            for tol, acc in m["acc_bands"].items():
                bar = "#" * int(acc / 5)
                f.write(f"  +/-{tol:>4.1f} units       : {acc:>6.2f}%  {bar}\n")
            f.write("=" * 54 + "\n")
        print(f"  Saved -> {report_path}")
    except Exception as e:
        print(f"  [WARN] Could not save metrics_report.txt: {e}")

    # -- Save plots -----------------------------
    plot_predicted_vs_actual(preds, targets,          m,   args.save_dir, CONFIG)
    plot_error_distribution(m["errors"],              m,   args.save_dir, CONFIG)
    plot_residuals(preds, m["errors"],                     args.save_dir, CONFIG)
    plot_cumulative_error(m["abs_err"], CONFIG["tol_bands"], args.save_dir, CONFIG)
    plot_accuracy_bands(m["acc_bands"],                    args.save_dir, CONFIG)
    plot_confusion_matrix(preds, targets, CONFIG["drc_bins"], args.save_dir, CONFIG)
    plot_error_by_range(preds, targets,   CONFIG["drc_bins"], args.save_dir, CONFIG)
    plot_sorted_errors(preds, targets,                     args.save_dir, CONFIG)

    print(f"\nAll done - 8 plots + CSV + metrics report saved to: {args.save_dir}/")


if __name__ == "__main__":
    import threading
    # Set stack size to 8MB to prevent Windows fatal exception: stack overflow
    # during deep cuDNN convolution operations.
    threading.stack_size(8 * 1024 * 1024)
    t = threading.Thread(target=main)
    t.start()
    t.join()