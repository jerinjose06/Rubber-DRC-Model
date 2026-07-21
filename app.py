import os
import io
import torch
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from PIL import Image
from torchvision import transforms

from model import DRCPredictor

# --- Logic from predict_gui.py ---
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

# Setup device and model globally
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_drc_model_swa.pth")

model = None
label_min = 30.0
label_max = 70.0
label_range = 40.0

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, label_min, label_max, label_range
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        label_min = ckpt.get("label_min", 30.0)
        label_max = ckpt.get("label_max", 70.0)
        label_range = label_max - label_min
        
        model = DRCPredictor(pretrained=False).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        print(f"Model loaded successfully on {device}.")
    else:
        print(f"Warning: Model checkpoint not found at {checkpoint_path}")
    yield

app = FastAPI(title="DRC Prediction API", lifespan=lifespan)

@app.post("/predict")
def predict(file: UploadFile = File(...)):
    if model is None:
        return JSONResponse(status_code=500, content={"error": "Model not loaded"})
    
    try:
        contents = file.file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"Invalid image file: {e}"})

    image_size = 224
    tta_tfs = get_tta_transforms(image_size)
    predictions = []
    
    with torch.no_grad():
        for i, tf in enumerate(tta_tfs):
            img_tensor = tf(pil_img).unsqueeze(0).to(device)
            # Handle mixed precision based on device
            if device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    out_norm = model(img_tensor)
            else:
                out_norm = model(img_tensor)
            
            out_raw = (out_norm.item() * label_range) + label_min
            predictions.append(out_raw)

    final_prediction = sum(predictions) / len(predictions)
    
    return {"drc_percentage": final_prediction, "num_views": len(tta_tfs)}

# Ensure static directory exists
os.makedirs(os.path.join(os.path.dirname(__file__), "static"), exist_ok=True)
# Mount static directory to serve frontend (e.g. index.html) at /
app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"), html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
