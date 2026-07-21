"""
train.py  -  DRC Predictor Training  (v4 - High-Accuracy Single Model)
=======================================================================
Key upgrades over v3:
  1. OneCycleLR  (Phase 2) — "super-convergence" cycling LR that escapes
                             local minima better than fixed cosine decay.
  2. CutMix  alongside MixUp — spatial patch mixing captures rubber spread
                                and shape cues more faithfully than global blending.
  3. Rank consistency loss — enforces correct DRC ordering between pairs of
                              samples in the same batch (structural constraint).
  4. Stronger augmentation — RandomAutocontrast / RandomEqualize target the
                              opacity and reflection cues specific to rubber.
  5. SWALR  (cyclic SWA) — proper cyclic LR during weight-averaging phase
                             instead of a fixed flat rate.
  6. Adaptive dropout  — Dropout rate in the head reduces from 0.4 → 0.2
                          as training progresses (less regularisation needed).
  7. 160 training epochs  -- more room for OneCycleLR to cycle and SWA to average.
  8. Label smoothing  -- small Gaussian noise on labels even in Phase 1
                         so the head does not overfit the exact train labels.
=======================================================================
"""

import os
import warnings
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from torch.optim.lr_scheduler import OneCycleLR
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torchvision import transforms
from torch.amp import GradScaler
from dataset import RubberDRCDataset
from model import DRCPredictor

warnings.filterwarnings("ignore", category=UserWarning, module="torch.optim.lr_scheduler")


# ================================================================
# ASYMMETRIC LOSS  (fixes systematic over-prediction bias)
# ================================================================
class AsymmetricSmoothL1Loss(nn.Module):
    """
    SmoothL1 loss with directional asymmetric penalty.

    penalize_over=True  : penalise over-prediction  (pred > target) more
    penalize_over=False : penalise under-prediction (pred < target) more

    EfficientNet-B1 consistently under-predicts by ~2 DRC units.
    Setting penalize_over=False with over_penalty=1.5 shifts the bias
    from -1.977 toward 0, while maintaining B1's lower error variance.
    """
    def __init__(self, beta: float = 0.1, over_penalty: float = 1.5,
                 penalize_over: bool = True):
        super().__init__()
        self.beta         = beta
        self.over_penalty = over_penalty
        self.penalize_over = penalize_over

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff      = pred - target
        abs_diff  = diff.abs()
        loss = torch.where(
            abs_diff < self.beta,
            0.5 * diff ** 2 / self.beta,
            abs_diff - 0.5 * self.beta
        )
        # Penalise the specified prediction direction more
        if self.penalize_over:
            # diff > 0 means pred > target (over-prediction)
            heavy = diff > 0
        else:
            # diff < 0 means pred < target (under-prediction)
            heavy = diff < 0
        weight = torch.where(
            heavy,
            torch.full_like(diff, self.over_penalty),
            torch.ones_like(diff)
        )
        return (loss * weight).mean()

# ================================================================
# CONFIG
# ================================================================
CONFIG = {
    "base_dir":        r"e:\Internship\Model building\split_dataset",
    "image_size":      224,
    "batch_size":      16,
    "num_epochs":      160,          # ↑ longer for better SWA averaging

    # Phase 1: head-only, clean labels (no MixUp/CutMix)
    "unfreeze_epoch":  22,
    "lr_head":         4e-4,

    # Phase 2: OneCycleLR peak LRs (discriminative)
    # OneCycleLR ramps from peak/25 -> peak -> peak/1e4 automatically
    "max_lr_head":     6e-5,
    "max_lr_bb_late":  1.2e-5,
    "max_lr_bb_mid":   4e-6,
    "max_lr_bb_early": 1e-6,

    "weight_decay_p1": 1e-4,
    "weight_decay_p2": 5e-5,

    "patience":        160,  # Effectively disabled to allow OneCycleLR to finish
    "tol_units":       5.0,
    "grad_clip":       0.4,

    "label_min":       35.0,
    "label_max":       95.0,

    # Augmentation (Phase 2 only for mix strategies)
    "mixup_alpha":     0.4,
    "cutmix_alpha":    1.0,
    "aug_prob":        0.55,
    "mixup_warmup":    12,

    # Label noise (both phases, different strength)
    "label_noise_p1":  0.15,
    "label_noise_p2":  0.35,

    # Rank consistency loss
    "rank_weight":     0.06,
    "rank_margin":     0.015,

    # Loss: symmetric SmoothL1 (best for Acc@+-5 with B0 backbone)
    "loss_beta":       0.1,
    "over_penalty":    1.0,          # 1.0 = symmetric
    "penalize_over":   True,         # irrelevant when over_penalty=1.0

    # SWA (Stochastic Weight Averaging)
    "swa_start":       110,         # start SWA at epoch 110
    "swa_lr":          3e-6,
    "swa_anneal":      10,

    "DEBUG_MODE": True,
}


# ================================================================
# CLI
# ================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Train DRC Predictor (v4)")
    p.add_argument("--seed",     type=int, default=42,
                   help="Random seed")
    p.add_argument("--save",     type=str, default="best_drc_model.pth",
                   help="Checkpoint save path")
    p.add_argument("--backbone", type=str, default="efficientnet_b0",
                   choices=["efficientnet_b0", "mobilenet_v3_small"],
                   help="Backbone architecture to use")
    p.add_argument("--all_data", action="store_true",
                   help="Train on ALL data (train+val = 162 samples) — "
                        "recommended for best single-model accuracy")
    return p.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


# ================================================================
# METRICS
# ================================================================
def compute_metrics(preds: torch.Tensor, targets: torch.Tensor, tol: float):
    diff  = preds - targets
    mae   = diff.abs().mean().item()
    rmse  = (diff ** 2).mean().sqrt().item()
    acc   = (diff.abs() <= tol).float().mean().item() * 100.0
    ss_r  = (diff ** 2).sum().item()
    ss_t  = ((targets - targets.mean()) ** 2).sum().item()
    r2    = 1.0 - ss_r / (ss_t + 1e-8)
    return mae, rmse, acc, r2


# ================================================================
# TRANSFORMS  (stronger augmentation targeting rubber cues)
# ================================================================
def get_transforms(image_size: int):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        # Geometry
        transforms.Resize((image_size + 48, image_size + 48)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(35),
        transforms.RandomPerspective(distortion_scale=0.25, p=0.4),

        # Colour / opacity / reflection cues
        transforms.ColorJitter(brightness=0.45, contrast=0.45,
                               saturation=0.4,  hue=0.10),
        transforms.RandomAutocontrast(p=0.35),   # ← targets opacity contrast
        transforms.RandomEqualize(p=0.10),        # ← spreads pixel histogram
        transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.35),

        # Texture / noise
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.5)),
        transforms.RandomGrayscale(p=0.04),       # prevents colour over-reliance

        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),

        # Occlusion regularisation
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_tf, val_tf


# ================================================================
# AUGMENTATION STRATEGIES
# ================================================================
def mixup_batch(images: torch.Tensor, targets: torch.Tensor, alpha: float):
    """Global linear interpolation of two samples."""
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(images.size(0), device=images.device)
    return (lam * images + (1 - lam) * images[idx],
            lam * targets + (1 - lam) * targets[idx])


def cutmix_batch(images: torch.Tensor, targets: torch.Tensor, alpha: float):
    """Paste a random patch from one sample onto another.
    Better than MixUp for spatial rubber features (shape, spread, texture patches).
    """
    lam  = float(np.random.beta(alpha, alpha))
    B, C, H, W = images.shape
    idx  = torch.randperm(B, device=images.device)

    cut_rat = np.sqrt(1.0 - lam)
    cut_w   = int(W * cut_rat)
    cut_h   = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = max(cx - cut_w // 2, 0);  x2 = min(cx + cut_w // 2, W)
    y1 = max(cy - cut_h // 2, 0);  y2 = min(cy + cut_h // 2, H)

    images_c = images.clone()
    images_c[:, :, y1:y2, x1:x2] = images[idx, :, y1:y2, x1:x2]
    lam_actual = 1.0 - (x2 - x1) * (y2 - y1) / (W * H)
    targets_c  = lam_actual * targets + (1 - lam_actual) * targets[idx]
    return images_c, targets_c


# ================================================================
# RANK CONSISTENCY LOSS
# ================================================================
def rank_consistency_loss(out_norm: torch.Tensor, tgt_norm: torch.Tensor,
                          margin: float) -> torch.Tensor:
    """
    Enforces correct ordering between pairs of samples.
    If sample A has higher true DRC than B, the model should also predict A > B.

    This adds a structural constraint that goes beyond per-sample MSE,
    helping the model capture the monotonic relationship between visual cues
    (opacity, colour depth) and DRC value.
    """
    n = out_norm.size(0)
    if n < 2:
        return torch.tensor(0.0, device=out_norm.device)
    half = max(n // 2, 1)
    idx_i = torch.randperm(n, device=out_norm.device)[:half]
    idx_j = torch.randperm(n, device=out_norm.device)[:half]

    target_sign = torch.sign(tgt_norm[idx_i] - tgt_norm[idx_j])
    pred_diff   = out_norm[idx_i] - out_norm[idx_j]
    # hinge: penalise when sign * diff < margin
    loss = torch.clamp(margin - target_sign * pred_diff, min=0.0).mean()
    return loss


# ================================================================
# DISCRIMINATIVE LR OPTIMIZER (Phase 2)
# ================================================================
def _params_from_blocks(model: DRCPredictor, start: int, end=None):
    return [p for m in list(model.features)[start:end]
            for p in m.parameters()]


def build_finetune_optimizer(model: DRCPredictor, cfg: dict) -> optim.AdamW:
    if model.backbone_type == "efficientnet_b0":
        late_params = _params_from_blocks(model, 6)
        mid_params = _params_from_blocks(model, 3, 6)
        early_params = _params_from_blocks(model, 0, 3)
    elif model.backbone_type == "mobilenet_v3_small":
        late_params = _params_from_blocks(model, 9)
        mid_params = _params_from_blocks(model, 4, 9)
        early_params = _params_from_blocks(model, 0, 4)
    else:
        raise ValueError(f"Unsupported backbone_type for optimizer: {model.backbone_type}")

    return optim.AdamW([
        {
            "params": (list(model.regressor.parameters()) +
                       list(model.attention.parameters()) +
                       list(model.color_extractor.parameters()) +
                       list(model.texture_extractor.parameters())),
            "lr": cfg["max_lr_head"] / 25,     # OneCycleLR will scale this up
        },
        {"params": late_params,
         "lr": cfg["max_lr_bb_late"] / 25},
        {"params": mid_params,
         "lr": cfg["max_lr_bb_mid"] / 25},
        {"params": early_params,
         "lr": cfg["max_lr_bb_early"] / 25},
    ], weight_decay=cfg["weight_decay_p2"])


# ================================================================
# ONE EPOCH
# ================================================================
def run_epoch(model, loader, criterion, optimizer, scaler,
              device, cfg, training: bool, epoch: int, phase: int,
              onecycle_scheduler=None):
    """
    onecycle_scheduler: if not None, .step() is called AFTER every batch
                        (required by OneCycleLR).
    All other schedulers are stepped once per epoch from main().
    """
    model.train() if training else model.eval()

    label_min   = cfg["label_min"]
    label_max   = cfg["label_max"]
    label_range = label_max - label_min
    debug_done  = False

    total_loss = 0.0
    all_preds, all_tgts = [], []

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images   = images.to(device)
            tgts_raw = labels.to(device).float().unsqueeze(1)
            tgts_norm = (tgts_raw - label_min) / label_range

            if training:
                # ── Label noise (both phases, different strength) ─────────
                noise_std = (cfg["label_noise_p1"] if phase == 1
                             else cfg["label_noise_p2"]) / label_range
                tgts_norm = (tgts_norm +
                    torch.randn_like(tgts_norm) * noise_std).clamp(0.0, 1.0)

                # ── Phase 2 only: CutMix / MixUp with warmup ramp ─────────
                if phase == 2:
                    p2ep = epoch - cfg["unfreeze_epoch"]
                    aug_prob = cfg["aug_prob"] * min(
                        1.0, p2ep / max(cfg["mixup_warmup"], 1))
                    r = np.random.random()
                    if r < aug_prob / 2:               # 27.5% → MixUp
                        images, tgts_norm = mixup_batch(
                            images, tgts_norm, cfg["mixup_alpha"])
                    elif r < aug_prob:                 # 27.5% → CutMix
                        images, tgts_norm = cutmix_batch(
                            images, tgts_norm, cfg["cutmix_alpha"])

                optimizer.zero_grad()
                with torch.amp.autocast("cuda"):
                    out_norm  = model(images)
                    main_loss = criterion(out_norm, tgts_norm)
                    # Rank loss (Phase 2 only — needs clean label ordering)
                    rank_l = (rank_consistency_loss(
                                  out_norm, tgts_norm, cfg["rank_margin"])
                              * cfg["rank_weight"]
                              if phase == 2 else 0.0)
                    loss = main_loss + rank_l

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()

                # OneCycleLR steps PER BATCH
                if onecycle_scheduler is not None:
                    onecycle_scheduler.step()
            else:
                with torch.amp.autocast("cuda"):
                    out_norm = model(images)
                    loss     = criterion(out_norm, tgts_norm)

            out_raw = out_norm.detach() * label_range + label_min

            if cfg["DEBUG_MODE"] and not debug_done and epoch == 1 and training:
                print(f"\n  [DEBUG] Labels  : "
                      f"min={tgts_raw.min():.2f}  max={tgts_raw.max():.2f}  "
                      f"mean={tgts_raw.mean():.2f}")
                print(f"  [DEBUG] Outputs : "
                      f"min={out_raw.min():.2f}  max={out_raw.max():.2f}  "
                      f"mean={out_raw.mean():.2f}\n")
                debug_done = True

            total_loss += loss.item() * images.size(0)
            all_preds.append(out_raw.cpu())
            all_tgts.append(tgts_raw.cpu())

    preds    = torch.cat(all_preds)
    targets  = torch.cat(all_tgts)
    avg_loss = total_loss / len(loader.dataset)
    mae, rmse, acc, r2 = compute_metrics(preds, targets, cfg["tol_units"])
    return avg_loss, mae, rmse, acc, r2


# ================================================================
# MAIN
# ================================================================
def main():
    args = parse_args()
    set_seed(args.seed)
    cfg  = CONFIG

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 72)
    print("  DRC PREDICTOR — Training v4  (OneCycleLR + CutMix + Rank Loss)")
    print("=" * 72)
    print(f"  Seed            : {args.seed}")
    print(f"  Device          : {device}")
    print(f"  All data mode   : {args.all_data}")
    print(f"  Save path       : {args.save}")
    print(f"  Label range     : [{cfg['label_min']}, {cfg['label_max']}]")
    print(f"  Phase 1         : epochs 1-22 "
          f"(head only, light noise, NO mix)")
    print(f"  Phase 2         : epochs {cfg['unfreeze_epoch']+1}+ "
          f"(OneCycleLR, CutMix+MixUp, rank loss)")
    print(f"  SWA starts      : epoch {cfg['swa_start']}")
    print(f"  Total epochs    : {cfg['num_epochs']}")
    print("=" * 72 + "\n")

    # Paths 
    base = cfg["base_dir"]

    def resolve(split, sub):
        p = os.path.join(base, split, sub)
        return p if os.path.exists(p) else p.replace("_preprocessed", "")

    train_csv     = os.path.join(base, "train", "labels.csv")
    train_img_dir = resolve("train", "images_preprocessed")
    val_csv       = os.path.join(base, "val",   "labels.csv")
    val_img_dir   = resolve("val",   "images_preprocessed")

    train_tf, val_tf = get_transforms(cfg["image_size"])

    train_ds = RubberDRCDataset(train_csv, train_img_dir, transform=train_tf)
    val_ds   = RubberDRCDataset(val_csv,   val_img_dir,   transform=val_tf)

    if args.all_data:
        val_ds_aug   = RubberDRCDataset(val_csv, val_img_dir, transform=train_tf)
        combined_ds  = ConcatDataset([train_ds, val_ds_aug])
        train_loader = DataLoader(combined_ds, batch_size=cfg["batch_size"],
                                  shuffle=True, num_workers=0, pin_memory=True)
        val_loader   = None
        print(f"  Training on ALL {len(combined_ds)} samples "
              f"(train + val combined - no val split)\n")
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"],
                                  shuffle=True, num_workers=0, pin_memory=True)
        val_loader   = DataLoader(val_ds, batch_size=cfg["batch_size"],
                                  shuffle=False, num_workers=0, pin_memory=True)
        print(f"  Train samples : {len(train_ds)}")
        print(f"  Val   samples : {len(val_ds)}\n")

    # Label sanity check
    if cfg["DEBUG_MODE"]:
        datasets_to_scan = [train_ds, val_ds_aug] if args.all_data else [train_ds]
        all_lbl = [float(d[i][1]) for d in datasets_to_scan for i in range(len(d))]
        lbl_t   = torch.tensor(all_lbl)
        print(f"  Label scan -> min={lbl_t.min():.2f}  max={lbl_t.max():.2f}  "
              f"mean={lbl_t.mean():.2f}  std={lbl_t.std():.2f}\n")

    # Model 
    model     = DRCPredictor(pretrained=True, backbone_type=args.backbone).to(device)
    swa_model = AveragedModel(model)
    swa_active = False

    total = sum(p.numel() for p in model.parameters())
    train_p1 = sum(p.numel() for p in model.parameters()
                   if "features" not in str([n for n, p2 in model.named_parameters()
                                             if p2 is p]))
    print(f"  Total parameters : {total:,}\n")

    # Phase 1 setup 
    for name, param in model.named_parameters():
        if "features" in name:
            param.requires_grad = False

    head_params  = [p for p in model.parameters() if p.requires_grad]
    optimizer_p1 = optim.AdamW(head_params, lr=cfg["lr_head"],
                               weight_decay=cfg["weight_decay_p1"])
    warmup  = optim.lr_scheduler.LinearLR(optimizer_p1, 0.05, 1.0, total_iters=5)
    cosine1 = optim.lr_scheduler.CosineAnnealingLR(
        optimizer_p1, T_max=max(cfg["unfreeze_epoch"] - 5, 1), eta_min=5e-6)
    sched_p1 = optim.lr_scheduler.SequentialLR(
        optimizer_p1, [warmup, cosine1], milestones=[5])

    criterion = AsymmetricSmoothL1Loss(
        beta=cfg["loss_beta"],
        over_penalty=cfg["over_penalty"],
        penalize_over=cfg["penalize_over"])
    direction = "over" if cfg["penalize_over"] else "under"
    print(f"  Loss: AsymmetricSmoothL1  "
          f"(beta={cfg['loss_beta']}, "
          f"penalize_{direction}={cfg['over_penalty']}x)\n")
    scaler    = GradScaler("cuda")

    best_val_mae   = float("inf")
    patience_count = 0
    history        = []
    phase          = 1
    optimizer      = optimizer_p1
    scheduler      = sched_p1
    onecycle_sched = None   # set in Phase 2
    swa_scheduler  = None

    # Log header 
    W = 88
    print("=" * W)
    if val_loader:
        print(f"{'Ep':>4} | {'Ph':>2} | {'SWA':>3} | "
              f"{'T-Loss':>8} | {'T-MAE':>7} | {'T-Acc%':>7} | "
              f"{'V-MAE':>7} | {'V-RMSE':>7} | {'V-R2':>6} | {'V-Acc%':>7}")
    else:
        print(f"{'Ep':>4} | {'Ph':>2} | {'SWA':>3} | "
              f"{'T-Loss':>8} | {'T-MAE':>7} | {'T-Acc%':>7}")
    print("=" * W)

    for epoch in range(1, cfg["num_epochs"] + 1):

        # Phase 1 -> 2 transition 
        if epoch == cfg["unfreeze_epoch"] + 1 and phase == 1:
            for p in model.parameters():
                p.requires_grad = True
            optimizer = build_finetune_optimizer(model, cfg)

            phase2_epochs = cfg["num_epochs"] - cfg["unfreeze_epoch"]
            steps_p2      = len(train_loader) * phase2_epochs

            # OneCycleLR - stepped PER BATCH inside run_epoch
            onecycle_sched = OneCycleLR(
                optimizer,
                max_lr=[
                    cfg["max_lr_head"],
                    cfg["max_lr_bb_late"],
                    cfg["max_lr_bb_mid"],
                    cfg["max_lr_bb_early"],
                ],
                total_steps=steps_p2,
                pct_start=0.25,          # 25% of steps for warmup
                anneal_strategy="cos",
                div_factor=25.0,         # initial_lr = max_lr / 25
                final_div_factor=1e4,    # final_lr = initial_lr / 1e4
            )

            # SWA scheduler (cyclic cosine LR for averaging phase)
            swa_scheduler = SWALR(
                optimizer,
                swa_lr=cfg["swa_lr"],
                anneal_epochs=cfg["swa_anneal"],
                anneal_strategy="cos",
            )

            phase    = 2
            scheduler = None          # OneCycleLR handles everything in Phase 2
            print(f"  [Phase 2] Backbone unfrozen.")
            print(f"  OneCycleLR: peak_head={cfg['max_lr_head']:.1e}  "
                  f"peak_bb_late={cfg['max_lr_bb_late']:.1e}")
            print(f"  CutMix + MixUp (prob={cfg['aug_prob']:.0%}, "
                  f"warmup={cfg['mixup_warmup']} epochs)")
            print(f"  Rank loss weight = {cfg['rank_weight']}")
            print()

        # Training 
        t_loss, t_mae, _, t_acc, _ = run_epoch(
            model, train_loader, criterion, optimizer, scaler,
            device, cfg, training=True, epoch=epoch, phase=phase,
            onecycle_scheduler=onecycle_sched)

        # Validation 
        v_str = ""
        v_mae = None
        if val_loader is not None:
            _, v_mae, v_rmse, v_acc, v_r2 = run_epoch(
                model, val_loader, criterion, optimizer, scaler,
                device, cfg, training=False, epoch=epoch, phase=phase,
                onecycle_scheduler=None)
            v_str = f" | {v_mae:>7.3f} | {v_rmse:>7.3f} | {v_r2:>6.3f} | {v_acc:>6.2f}%"

        # Phase 1 scheduler (per-epoch)
        if phase == 1 and scheduler is not None:
            scheduler.step()

        # SWA accumulation 
        swa_flag = "   "
        if epoch >= cfg["swa_start"]:
            # Switch to SWA cyclic LR once SWA starts
            if not swa_active:
                print(f"  [SWA] Weight averaging starts at epoch {epoch}.")
            print(f"  SWALR: swa_lr={cfg['swa_lr']:.1e}  "
                  f"anneal={cfg['swa_anneal']} epochs")
            print()
            onecycle_sched = None   # stop OneCycleLR

            swa_model.update_parameters(model)
            swa_scheduler.step()
            swa_active = True
            swa_flag   = "SWA"

        # ── Save best checkpoint ───────────────────────────────────────
        saved = ""
        if v_mae is not None:
            history.append({"epoch": epoch, "v_mae": v_mae})
            if v_mae < best_val_mae:
                best_val_mae   = v_mae
                patience_count = 0
                torch.save({
                    "epoch":      epoch,
                    "state_dict": model.state_dict(),
                    "val_mae":    v_mae,
                    "label_min":  cfg["label_min"],
                    "label_max":  cfg["label_max"],
                    "backbone_type": args.backbone,
                }, args.save)
                saved = " *"
            else:
                patience_count += 1

        print(f"{epoch:>4} | P{phase} | {swa_flag} | "
              f"{t_loss:>8.4f} | {t_mae:>7.3f} | {t_acc:>6.2f}%"
              f"{v_str}{saved}")

        # Early stopping (split training only)
        if val_loader is not None and patience_count >= cfg["patience"]:
            print(f"\n  Early stopping at epoch {epoch}  "
                  f"(no improvement for {cfg['patience']} epochs).")
            break

    # ── SWA finalisation ───────────────────────────────────────────────
    if swa_active:
        print("\n  Updating SWA batch norm statistics ...")
        update_bn(train_loader, swa_model, device=device)

        # Evaluate SWA model on val
        if val_loader is not None:
            label_range = cfg["label_max"] - cfg["label_min"]
            swa_model.eval()
            sp, st = [], []
            with torch.no_grad():
                for imgs, lbs in val_loader:
                    imgs = imgs.to(device)
                    with torch.amp.autocast("cuda"):
                        out = swa_model(imgs)
                    sp.append((out * label_range + cfg["label_min"]).cpu())
                    st.append(lbs.unsqueeze(1))
            sp, st = torch.cat(sp), torch.cat(st)
            swa_mae, _, swa_acc, swa_r2 = compute_metrics(sp, st, cfg["tol_units"])
            improved = "<- BETTER" if swa_mae < best_val_mae else ""
            print(f"\n  Regular best  MAE = {best_val_mae:.3f}")
            print(f"  SWA model     MAE = {swa_mae:.3f}  "
                  f"R2={swa_r2:.3f}  Acc@+-5={swa_acc:.1f}%  {improved}")
            if swa_mae < best_val_mae:
                best_val_mae = swa_mae

        # Save SWA checkpoint
        swa_path = args.save.replace(".pth", "_swa.pth")
        torch.save({
            "epoch":      cfg["num_epochs"],
            "state_dict": swa_model.module.state_dict(),
            "val_mae":    best_val_mae,
            "label_min":  cfg["label_min"],
            "label_max":  cfg["label_max"],
            "is_swa":     True,
            "backbone_type": args.backbone,
        }, swa_path)
        print(f"\n  SWA checkpoint saved: {swa_path}")

        # ── Phase 3: clean-label head recalibration ───────────────────
        # CutMix/MixUp in P2 can leave the model slightly miscalibrated
        # for clean inference images.  A short fine-tuning pass on clean
        # data (no mixing, head+attention only, very low LR) polishes
        # the SWA model without losing its generalisation benefits.
        P3_EPOCHS  = 20
        P3_LR      = 3e-7

        print(f"\n  [Phase 3] Clean-label head recalibration")
        print(f"  {P3_EPOCHS} epochs, LR={P3_LR:.1e}, head+attention only")

        # Extract the inner model from SWA wrapper
        p3_model = swa_model.module
        p3_model.train()

        # Freeze backbone and multi-branch extractors; only head+attention
        for param in p3_model.features.parameters():
            param.requires_grad = False
        for param in p3_model.color_extractor.parameters():
            param.requires_grad = False
        for param in p3_model.texture_extractor.parameters():
            param.requires_grad = False
        for param in p3_model.regressor.parameters():
            param.requires_grad = True
        for param in p3_model.attention.parameters():
            param.requires_grad = True

        p3_opt = optim.AdamW(
            filter(lambda p: p.requires_grad, p3_model.parameters()),
            lr=P3_LR, weight_decay=1e-4)
        p3_criterion = nn.SmoothL1Loss(beta=0.1)

        # Clean-image transform (no RandomErasing, no mixing)
        clean_tf = transforms.Compose([
            transforms.Resize((cfg["image_size"] + 32, cfg["image_size"] + 32)),
            transforms.RandomCrop(cfg["image_size"]),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        # Build a clean dataloader over ALL available training data
        p3_datasets = []
        for _split in ["train", "val"]:
            _csv = os.path.join(cfg["base_dir"], _split, "labels.csv")
            _img = os.path.join(cfg["base_dir"], _split, "images_preprocessed")
            if not os.path.exists(_img):
                _img = os.path.join(cfg["base_dir"], _split, "images")
            if os.path.exists(_csv):
                p3_datasets.append(
                    RubberDRCDataset(_csv, _img, transform=clean_tf))

        p3_loader = DataLoader(
            ConcatDataset(p3_datasets) if len(p3_datasets) > 1 else p3_datasets[0],
            batch_size=cfg["batch_size"], shuffle=True,
            num_workers=0, pin_memory=True)

        label_range_p3 = cfg["label_max"] - cfg["label_min"]
        p3_scaler = GradScaler("cuda")

        for ep3 in range(1, P3_EPOCHS + 1):
            p3_model.train()
            ep3_loss = 0.0
            ep3_n = 0
            for imgs, lbs in p3_loader:
                imgs = imgs.to(device)
                tgts = ((lbs.float() - cfg["label_min"]) /
                        label_range_p3).to(device).unsqueeze(1)
                p3_opt.zero_grad()
                with torch.amp.autocast("cuda"):
                    out = p3_model(imgs)
                    loss = p3_criterion(out, tgts)
                p3_scaler.scale(loss).backward()
                p3_scaler.step(p3_opt)
                p3_scaler.update()
                ep3_loss += loss.item() * imgs.size(0)
                ep3_n    += imgs.size(0)
            avg_loss = ep3_loss / ep3_n
            print(f"    P3 ep {ep3:>2}/{P3_EPOCHS}  loss={avg_loss:.5f}")

        # Re-enable all params and save Phase-3-polished checkpoint
        for param in p3_model.parameters():
            param.requires_grad = True

        torch.save({
            "epoch":      cfg["num_epochs"],
            "state_dict": p3_model.state_dict(),
            "val_mae":    best_val_mae,
            "label_min":  cfg["label_min"],
            "label_max":  cfg["label_max"],
            "is_swa":     True,
            "phase3":     True,
            "backbone_type": args.backbone,
        }, swa_path)
        print(f"  Phase 3 checkpoint saved: {swa_path}")




    # ── Final summary ─────────────────────────────────────────────────
    print("\n" + "=" * W)
    print("  TRAINING COMPLETE")
    if val_loader is not None and history:
        best = min(history, key=lambda r: r["v_mae"])
        print(f"  Best Val MAE   : {best_val_mae:.3f} DRC units")
        print(f"  Best epoch     : {best['epoch']}")
    print(f"  Saved to       : {args.save}")
    if swa_active:
        print(f"  SWA saved to   : {args.save.replace('.pth','_swa.pth')}")
    print()

    if args.all_data:
        swa_path = args.save.replace(".pth", "_swa.pth")
        print(f"  Evaluate with TTA:")
        print(f"    python evaluate.py --checkpoint {swa_path} --tta")
    print()


if __name__ == "__main__":
    main()
