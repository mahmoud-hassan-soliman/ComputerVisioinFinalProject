# CSE 429 Final Project: AI-Generated vs. Real Image Detection

**Egypt-Japan University of Science and Technology (E-JUST)**
**Course:** CSE 429 — Computer Vision and Pattern Recognition
**Instructor:** Dr. Ahmed Gomaa

---

## Overview

A binary image classifier that detects whether an input image is:
- **REAL** — a genuine photograph
- **FAKE** — an AI-generated image (Stable Diffusion, DALL-E, Midjourney, etc.)

**Model:** EfficientNet-B3 fine-tuned on the CIFAKE dataset (120,000 images).

---

## Project Structure

```
.
├── train.py          # Full training pipeline (data, model, eval, plots)
├── app.py            # FastAPI REST API for deployment
├── Dockerfile        # Docker image for containerized deployment
├── requirements.txt  # Python dependencies
├── results/          # Auto-generated: curves, confusion matrix, metrics
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── model_comparison.png
│   ├── metrics.json
│   └── history.json
└── best_model.pth    # Saved model checkpoint (after training)
```

---

## Setup & Installation

```bash
# 1. Clone / download the project
git clone https://github.com/your-repo/cse429-final-project
cd cse429-final-project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download CIFAKE dataset from Kaggle
# https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
# Extract so that you have:
#   ./cifake/train/FAKE/
#   ./cifake/train/REAL/
#   ./cifake/test/FAKE/
#   ./cifake/test/REAL/
```

---

## Training

```bash
python train.py
```

This will:
1. Load CIFAKE (train/val/test split)
2. Fine-tune EfficientNet-B3 with early stopping
3. Evaluate on the test set and print all metrics
4. Save plots to `./results/`

---

## Deployment (FastAPI)

### Local run
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

### Docker
```bash
docker build -t fake-detector .
docker run -p 8000:8000 fake-detector
```

### API Usage
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@your_image.jpg"
```

**Response:**
```json
{
  "filename": "your_image.jpg",
  "prediction": "FAKE",
  "confidence": 0.9823,
  "probabilities": {
    "FAKE": 0.9823,
    "REAL": 0.0177
  }
}
```

Interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Results (Expected)

| Model              | Accuracy | AUC-ROC | F1-Score |
|--------------------|----------|---------|----------|
| Simple CNN         | 81.2%    | 0.885   | 0.808    |
| ResNet-50          | 94.4%    | 0.981   | 0.942    |
| **EfficientNet-B3 (Ours)** | **~96%** | **~0.99** | **~0.96** |

---

## References

1. Bird, J.J. & Lotfi, A. (2024). *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images.* IEEE Access.
2. Tan, M. & Le, Q.V. (2019). *EfficientNet: Rethinking Model Scaling for CNNs.* ICML.
3. Selvaraju, R.R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks.* ICCV.
4. Ho, J. et al. (2020). *Denoising Diffusion Probabilistic Models.* NeurIPS.
