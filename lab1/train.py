import os

# Перенаправляем кэш Hugging Face на hot_store
BASE = "/mnt/hot_store/ext_home/khodzhametova"
os.environ["HF_HOME"] = f"{BASE}/hf_cache"
os.environ["HF_HUB_CACHE"] = f"{BASE}/hf_cache/hub"
os.environ["TRANSFORMERS_CACHE"] = f"{BASE}/hf_cache/transformers"

import copy
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix
from transformers import AutoTokenizer
import matplotlib.pyplot as plt

from model import CLSCrossAttentionFusion
from data import AudioTextDataset

DATA_DIR = Path("data")
CSV_PATH = DATA_DIR / "data.csv"
CKPT_PATH = Path("checkpoints/cls_xattn.pt")
PLOT_DIR = Path("plots")
CKPT_PATH.parent.mkdir(exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def prepare_data():
    df = pd.read_csv(CSV_PATH)
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["language"], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["language"], random_state=42
    )
    le = LabelEncoder()
    le.fit(df["language"])
    return train_df, val_df, test_df, le


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for batch in loader:
        spec = batch["spectrogram"].to(device)
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        outputs = model(spec, ids, mask)
        total_loss += criterion(outputs, labels).item()
        preds = outputs.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return total_loss / len(loader), correct / total, all_preds, all_labels


def plot_curves(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Saved curves to {path}")


def plot_confusion(labels, preds, class_names, path):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Saved confusion matrix to {path}")


def main():
    set_seed(42)
    train_df, val_df, test_df, le = prepare_data()
    print("Train/Val/Test:", train_df.shape, val_df.shape, test_df.shape)

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    train_ds = AudioTextDataset(train_df, le, tokenizer)
    val_ds = AudioTextDataset(val_df, le, tokenizer)
    test_ds = AudioTextDataset(test_df, le, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    model = CLSCrossAttentionFusion(num_classes=len(le.classes_)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=5e-4, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

    val_window = deque(maxlen=3)
    best_val, best_state, best_epoch = 0.0, None, -1
    patience, min_delta, no_improve = 5, 1e-4, 0

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    epochs = 15

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for batch in train_loader:
            spec = batch["spectrogram"].to(device)
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            outputs = model(spec, ids, mask)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        tr_loss, tr_acc = total_loss / len(train_loader), correct / total
        va_loss, va_acc, _, _ = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        val_window.append(va_acc)
        va_smooth = sum(val_window) / len(val_window)
        improved = va_smooth > best_val + min_delta
        if improved:
            best_val, best_epoch = va_smooth, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        flag = "*best*" if improved else f"(no improve {no_improve}/{patience})"
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train {tr_loss:.4f}/{tr_acc:.4f} | "
              f"Val {va_loss:.4f}/{va_acc:.4f} | "
              f"Smoothed {va_smooth:.4f} {flag}")

        scheduler.step()
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    model.load_state_dict(best_state)
    print(f"Best smoothed val: {best_val:.4f} @ epoch {best_epoch}")

    te_loss, te_acc, te_preds, te_labels = evaluate(model, test_loader, criterion, device)
    print(f"Test: loss={te_loss:.4f}  acc={te_acc:.4f}")

    # Визуализация
    plot_curves(history, PLOT_DIR / "training_curves.png")
    plot_confusion(te_labels, te_preds, list(le.classes_), PLOT_DIR / "confusion_matrix.png")

    torch.save({
        "model_state": model.state_dict(),
        "label_classes": list(le.classes_),
        "best_val": best_val,
        "best_epoch": best_epoch,
    }, CKPT_PATH)
    print(f"Checkpoint saved to {CKPT_PATH}")


if __name__ == "__main__":
    main()