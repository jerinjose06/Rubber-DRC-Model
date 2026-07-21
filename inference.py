"""
inference.py  —  Run DRC prediction on a single image or a folder.

Usage:
    python inference.py --image path/to/leaf.jpg
    python inference.py --folder path/to/images/
    python inference.py --image leaf.jpg --checkpoint best_drc_model.pth
"""

import os
import argparse
import torch
from torchvision import transforms
from PIL import Image
from model import DRCPredictor


# ── Defaults (must match training CONFIG) ──────────────────────────
DEFAULT_CHECKPOINT = "best_drc_model.pth"
IMAGE_SIZE         = 224


def load_model(checkpoint_path: str, device: torch.device) -> tuple:
    """Load model and label normalisation params from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device)

    model = DRCPredictor(pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    label_min = ckpt.get("label_min", 30.0)
    label_max = ckpt.get("label_max", 70.0)
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")
    print(f"  Val MAE at save  : {ckpt.get('val_mae', '?'):.3f} DRC units")
    print(f"  Label range      : [{label_min}, {label_max}]\n")
    return model, label_min, label_max


def get_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def predict_image(image_path: str, model, transform,
                  label_min: float, label_max: float,
                  device: torch.device) -> float:
    """Return predicted DRC value for a single image."""
    img    = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)   # (1, 3, H, W)

    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            output_norm = model(tensor)               # (1, 1) in [0, 1]

    drc = output_norm.item() * (label_max - label_min) + label_min
    return round(drc, 3)


def main():
    parser = argparse.ArgumentParser(description="DRC Predictor Inference")
    parser.add_argument("--image",      type=str, default=None,
                        help="Path to a single image")
    parser.add_argument("--folder",     type=str, default=None,
                        help="Path to a folder of images")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT,
                        help="Path to model checkpoint (.pth)")
    args = parser.parse_args()

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, label_min, label_max = load_model(args.checkpoint, device)
    transform = get_transform()

    EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    if args.image:
        drc = predict_image(args.image, model, transform,
                            label_min, label_max, device)
        print(f"Predicted DRC: {drc:.3f}  ({os.path.basename(args.image)})")

    elif args.folder:
        files = sorted([
            f for f in os.listdir(args.folder)
            if os.path.splitext(f)[1].lower() in EXTS
        ])
        if not files:
            print(f"No images found in {args.folder}")
            return

        print(f"{'Image':<40} {'Predicted DRC':>14}")
        print("-" * 56)
        predictions = []
        for fname in files:
            path = os.path.join(args.folder, fname)
            drc  = predict_image(path, model, transform,
                                 label_min, label_max, device)
            predictions.append(drc)
            print(f"{fname:<40} {drc:>14.3f}")

        print("-" * 56)
        print(f"{'Mean DRC':<40} {sum(predictions)/len(predictions):>14.3f}")
        print(f"{'Min  DRC':<40} {min(predictions):>14.3f}")
        print(f"{'Max  DRC':<40} {max(predictions):>14.3f}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
