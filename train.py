"""
CSE 429 Final Project: AI-Generated vs. Real Image Detection
============================================================
EfficientNet-B3 fine-tuned on CIFAKE dataset (Kaggle)
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)
from tqdm import tqdm
import timm
import json
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. REPRODUCIBILITY
# ─────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ─────────────────────────────────────────────
# 2. CONFIGURATION
# ─────────────────────────────────────────────
CFG = {
    "data_dir": "./cifake",        # Dataset root (FAKE/ and REAL/ subdirs)
    "img_size": 224,
    "batch_size": 64,
    "num_epochs": 20,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "patience": 5,                 # Early stopping patience
    "num_classes": 2,
    "model_name": "efficientnet_b3",
    "checkpoint_path": "./best_model.pth",
    "results_dir": "./results",
}
os.makedirs(CFG["results_dir"], exist_ok=True)


# ─────────────────────────────────────────────
# 3. TRANSFORMS
# ─────────────────────────────────────────────
train_transforms = transforms.Compose([
    transforms.Resize((CFG["img_size"], CFG["img_size"])),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_transforms = transforms.Compose([
    transforms.Resize((CFG["img_size"], CFG["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────
# 4. DATASET LOADING
# ─────────────────────────────────────────────
def load_datasets(data_dir):
    """
    Expects:
        data_dir/train/FAKE/...
        data_dir/train/REAL/...
        data_dir/test/FAKE/...
        data_dir/test/REAL/...
    """
    full_train = ImageFolder(os.path.join(data_dir, "train"), transform=train_transforms)
    test_dataset = ImageFolder(os.path.join(data_dir, "test"), transform=val_transforms)

    # Split train → 90% train / 10% val
    n = len(full_train)
    n_val = int(0.1 * n)
    n_train = n - n_val
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_train, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )
    # Override val transform
    val_dataset.dataset.transform = val_transforms

    print(f"Train: {n_train} | Val: {n_val} | Test: {len(test_dataset)}")
    print(f"Classes: {full_train.class_to_idx}")

    train_loader = DataLoader(train_dataset, batch_size=CFG["batch_size"],
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=CFG["batch_size"],
                            shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=CFG["batch_size"],
                             shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, val_loader, test_loader, full_train.class_to_idx


# ─────────────────────────────────────────────
# 5. MODEL
# ─────────────────────────────────────────────
def build_model(model_name="efficientnet_b3", num_classes=2, pretrained=True):
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model.to(DEVICE)


# ─────────────────────────────────────────────
# 6. TRAINING
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, scaler):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for imgs, labels in tqdm(loader, desc="Train", leave=False):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            outputs = model(imgs)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Eval", leave=False):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * imgs.size(0)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc, np.array(all_preds), np.array(all_labels), np.array(all_probs)


def train(model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                            weight_decay=CFG["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["num_epochs"])
    scaler = torch.cuda.amp.GradScaler()

    best_val_acc = 0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, CFG["num_epochs"] + 1):
        print(f"\nEpoch {epoch}/{CFG['num_epochs']}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler)
        val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), CFG["checkpoint_path"])
            print(f"  ✓ Saved best model (val_acc={val_acc:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= CFG["patience"]:
                print(f"  Early stopping triggered at epoch {epoch}")
                break

    return history


# ─────────────────────────────────────────────
# 7. EVALUATION & PLOTS
# ─────────────────────────────────────────────
def compute_metrics(preds, labels, probs, class_names=["FAKE", "REAL"]):
    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds),
        "recall": recall_score(labels, preds),
        "f1": f1_score(labels, preds),
        "roc_auc": roc_auc_score(labels, probs),
    }
    for k, v in metrics.items():
        print(f"  {k.upper():12s}: {v:.4f}")
    return metrics


def plot_training_curves(history, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], "b-o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], "r-o", label="Val Loss")
    axes[0].set_title("Loss Curves", fontsize=14)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(True)

    axes[1].plot(epochs, history["train_acc"], "b-o", label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], "r-o", label="Val Acc")
    axes[1].set_title("Accuracy Curves", fontsize=14)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].legend(); axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=150)
    plt.close()
    print("  Saved training_curves.png")


def plot_confusion_matrix(labels, preds, class_names, save_dir):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, linecolor="gray")
    plt.title("Confusion Matrix", fontsize=14)
    plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=150)
    plt.close()
    print("  Saved confusion_matrix.png")


def plot_roc_curve(labels, probs, save_dir):
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, "b-", lw=2, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve", fontsize=14)
    plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "roc_curve.png"), dpi=150)
    plt.close()
    print("  Saved roc_curve.png")


def plot_model_comparison(results_dict, save_dir):
    """Bar chart comparing multiple models."""
    models = list(results_dict.keys())
    accs = [results_dict[m]["accuracy"] for m in models]
    aucs = [results_dict[m]["roc_auc"] for m in models]
    f1s = [results_dict[m]["f1"] for m in models]

    x = np.arange(len(models))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width, accs, width, label="Accuracy", color="#4C72B0")
    ax.bar(x, aucs, width, label="AUC-ROC", color="#DD8452")
    ax.bar(x + width, f1s, width, label="F1-Score", color="#55A868")
    ax.set_xticks(x); ax.set_xticklabels(models, fontsize=12)
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("Score"); ax.set_title("Model Comparison", fontsize=14)
    ax.legend(); ax.grid(axis="y", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "model_comparison.png"), dpi=150)
    plt.close()
    print("  Saved model_comparison.png")


# ─────────────────────────────────────────────
# 8. GRAD-CAM EXPLAINABILITY
# ─────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, img_tensor, class_idx=None):
        self.model.zero_grad()
        output = self.model(img_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        output[0, class_idx].backward()
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.squeeze().cpu().numpy(), class_idx


def visualize_gradcam(model, img_path, val_transforms, class_names, save_path):
    """Generate and save a Grad-CAM visualization for a single image."""
    import matplotlib.cm as mcm

    img = Image.open(img_path).convert("RGB")
    tensor = val_transforms(img).unsqueeze(0).to(DEVICE)

    # Get last conv layer of EfficientNet-B3
    target_layer = model.conv_head
    gcam = GradCAM(model, target_layer)
    cam, pred_idx = gcam.generate(tensor)

    # Resize CAM to image size
    cam_resized = np.array(Image.fromarray(np.uint8(cam * 255)).resize(
        img.size, Image.BILINEAR)) / 255.0
    colormap = mcm.get_cmap("jet")(cam_resized)[:, :, :3]
    img_np = np.array(img) / 255.0
    overlay = 0.5 * img_np + 0.5 * colormap

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img); axes[0].set_title("Original"); axes[0].axis("off")
    axes[1].imshow(cam_resized, cmap="jet"); axes[1].set_title("Grad-CAM"); axes[1].axis("off")
    axes[2].imshow(overlay); axes[2].set_title(f"Overlay (Pred: {class_names[pred_idx]})"); axes[2].axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ─────────────────────────────────────────────
# 9. INFERENCE (single image)
# ─────────────────────────────────────────────
def predict_image(img_path, model, class_names=["FAKE", "REAL"]):
    """Predict a single image and return (class_name, confidence)."""
    model.eval()
    img = Image.open(img_path).convert("RGB")
    tensor = val_transforms(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)[0]
    pred_idx = probs.argmax().item()
    return class_names[pred_idx], float(probs[pred_idx])


# ─────────────────────────────────────────────
# 10. MAIN PIPELINE
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("CSE 429 — AI-Generated vs. Real Image Detection")
    print("=" * 60)

    # --- Data ---
    print("\n[1/5] Loading datasets...")
    train_loader, val_loader, test_loader, class_to_idx = load_datasets(CFG["data_dir"])
    class_names = {v: k for k, v in class_to_idx.items()}
    cn_list = [class_names[i] for i in range(CFG["num_classes"])]

    # --- Model ---
    print("\n[2/5] Building EfficientNet-B3 model...")
    model = build_model(CFG["model_name"], CFG["num_classes"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}")

    # --- Training ---
    print("\n[3/5] Training model...")
    history = train(model, train_loader, val_loader)
    plot_training_curves(history, CFG["results_dir"])
    with open(os.path.join(CFG["results_dir"], "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # --- Evaluation ---
    print("\n[4/5] Evaluating on test set...")
    model.load_state_dict(torch.load(CFG["checkpoint_path"], map_location=DEVICE))
    criterion = nn.CrossEntropyLoss()
    _, _, preds, labels, probs = evaluate(model, test_loader, criterion)

    metrics = compute_metrics(preds, labels, probs, cn_list)
    with open(os.path.join(CFG["results_dir"], "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion_matrix(labels, preds, cn_list, CFG["results_dir"])
    plot_roc_curve(labels, probs, CFG["results_dir"])

    # --- Baselines comparison placeholder ---
    print("\n[5/5] Generating comparison chart (placeholder values)...")
    results_dict = {
        "Simple CNN": {"accuracy": 0.812, "roc_auc": 0.885, "f1": 0.808},
        "ResNet-50":  {"accuracy": 0.944, "roc_auc": 0.981, "f1": 0.942},
        "EfficientNet-B3 (Ours)": metrics,
    }
    plot_model_comparison(results_dict, CFG["results_dir"])

    print("\n✓ Pipeline complete. Results saved to:", CFG["results_dir"])


if __name__ == "__main__":
    main()
