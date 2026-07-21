import os
import torch
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image
import numpy as np
from torchvision import transforms

from model import DRCPredictor

def get_tta_transforms(image_size: int) -> list:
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
        transforms.Compose(base),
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
        _make([]),
        _make([transforms.RandomHorizontalFlip(p=1.0)]),
        _make([transforms.RandomVerticalFlip(p=1.0)]),
        _make([transforms.RandomHorizontalFlip(p=1.0),
               transforms.RandomVerticalFlip(p=1.0)]),
        _rot(90),
        _rot(180),
        _rot(270),
        _make([transforms.RandomRotation((45, 45))]),
    ]

def main():
    # Hide the main Tkinter window
    root = tk.Tk()
    root.withdraw() 
    
    # Force window to top
    root.attributes('-topmost', True)

    # 1. Ask user for image using OS file browser
    img_path = filedialog.askopenfilename(
        title="Select a Rubber Image to Predict",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG"), ("All files", "*.*")]
    )
    
    if not img_path:
        print("No image selected. Exiting.")
        return

    # 2. Setup Device and Load Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nLoading model on {device}...")
    
    checkpoint_path = r"e:\Internship\Model building\best_drc_model_swa.pth"
    if not os.path.exists(checkpoint_path):
        messagebox.showerror("Error", f"Could not find model checkpoint at:\n{checkpoint_path}")
        return

    # Load checkpoint safely
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    label_min = ckpt.get("label_min", 30.0)
    label_max = ckpt.get("label_max", 70.0)
    label_range = label_max - label_min

    # Initialize model Architecture (EfficientNet-B0)
    model = DRCPredictor(pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # 3. Load Selected Image
    try:
        pil_img = Image.open(img_path).convert("RGB")
    except Exception as e:
        messagebox.showerror("Error", f"Failed to open image:\n{e}")
        return

    # 4. Predict using 12-view TTA
    image_size = 224 # Best configuration size
    tta_tfs = get_tta_transforms(image_size)
    
    print(f"Running prediction on: {os.path.basename(img_path)}")
    print(f"Using {len(tta_tfs)}-view Test-Time Augmentation (TTA)...")
    
    predictions = []
    
    with torch.no_grad():
        for i, tf in enumerate(tta_tfs):
            # Apply transform and add batch dimension -> shape (1, 3, 224, 224)
            img_tensor = tf(pil_img).unsqueeze(0).to(device)
            
            with torch.amp.autocast("cuda"):
                out_norm = model(img_tensor)
            
            # De-normalize output back to percentage
            out_raw = (out_norm.item() * label_range) + label_min
            predictions.append(out_raw)
            print(f"  View {i+1:02d}: {out_raw:.2f}%")

    final_prediction = sum(predictions) / len(predictions)
    print(f"\n=> Final Averaged Prediction: {final_prediction:.2f}%\n")

    # 5. Show Result GUI Popup
    messagebox.showinfo(
        "DRC Prediction Result", 
        f"Selected Image: {os.path.basename(img_path)}\n\n"
        f"Predicted DRC: {final_prediction:.2f}%\n\n"
        f"(Averaged across {len(tta_tfs)} TTA views)"
    )

if __name__ == "__main__":
    main()
