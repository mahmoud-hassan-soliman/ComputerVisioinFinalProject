"""
CSE 429 Final Project — FastAPI Deployment
==========================================
Serves the trained EfficientNet-B3 model via REST API.

Run:
    uvicorn app:app --host 0.0.0.0 --port 8000

Endpoints:
    POST /predict  — Upload an image, get REAL/FAKE prediction
    GET  /health   — Health check
    GET  /docs     — Interactive Swagger UI
"""

import io
import torch
import timm
import numpy as np
from PIL import Image
from torchvision import transforms
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
MODEL_PATH = "./best_model.pth"
NUM_CLASSES = 2
IMG_SIZE = 224
CLASS_NAMES = ["FAKE", "REAL"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────
preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ─────────────────────────────────────────────
# Load model once at startup
# ─────────────────────────────────────────────
def load_model():
    model = timm.create_model("efficientnet_b3", pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

# ─────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────
app = FastAPI(
    title="AI vs Real Image Detector",
    description=(
        "CSE 429 Final Project — Detects whether an uploaded image is "
        "AI-generated (FAKE) or a real photograph (REAL). "
        "Uses EfficientNet-B3 fine-tuned on CIFAKE."
    ),
    version="1.0.0",
)


class PredictionResponse(BaseModel):
    filename: str
    prediction: str
    confidence: float
    probabilities: dict


@app.get("/health")
def health_check():
    return {"status": "ok", "device": str(DEVICE), "model": "efficientnet_b3"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """
    Upload a JPEG or PNG image and receive:
    - **prediction**: REAL or FAKE
    - **confidence**: probability of the predicted class (0–1)
    - **probabilities**: full probability distribution over classes
    """
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=400,
            detail="Only JPEG and PNG images are supported."
        )

    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded image.")

    tensor = preprocess(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    return PredictionResponse(
        filename=file.filename,
        prediction=CLASS_NAMES[pred_idx],
        confidence=round(float(probs[pred_idx]), 4),
        probabilities={
            CLASS_NAMES[i]: round(float(probs[i]), 4)
            for i in range(NUM_CLASSES)
        },
    )


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
