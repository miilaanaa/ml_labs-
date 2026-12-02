import os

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

from model import MTLCrossAttentionFusion
from data import AudioTextDataset

DATA_DIR = Path("data")
CSV_PATH = DATA_DIR / "data.csv"
CKPT_PATH = Path("checkpoints/mtl_xattn.pt")
PLOT_DIR = Path("plots")
CKPT_PATH.parent.mkdir(exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Вес в общей функции потерь
ALPHA = 1.0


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
    le_lang = LabelEncoder().fit(df["language"])
    le_gender = LabelEncoder().fit(df["gender"].astype(str))
    return train_df, val_df, test_df, le_lang, le_gender


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct_lang, correct_gender, total = 0.0, 0, 0, 0
    all_preds_lang, all_labels_lang = [], []
    all_preds_gender, all_labels_gender = [], []

    for batch in loader:
        spec = batch["spectrogram"].to(device)
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        lang_labels = batch["language_label"].to(device)
        gender_labels = batch["gender_label"].to(device)

        logits_lang, logits_gender = model(spec, ids, mask)

        loss_lang = criterion(logits_lang, lang_labels)
        loss_gender = criterion(logits_gender, gender_labels)
        loss = loss_lang + ALPHA * loss_gender

        total_loss += loss.item()
        correct_lang += (logits_lang.argmax(1) == lang_labels).sum().item()
        correct_gender += (logits_gender.argmax(1) == gender_labels).sum().item()
        total += lang_labels.size(0)

        all_preds_lang.extend(logits_lang.argmax(1).cpu().numpy())
        all_labels_lang.extend(lang_labels.cpu().numpy())
        all_preds_gender.extend(logits_gender.argmax(1).cpu().numpy())
        all_labels_gender.extend(gender_labels.cpu().numpy())

    return (total_loss / len(loader),
            correct_lang / total, correct_gender / total,
            all_preds_lang, all_labels_lang,
            all_preds_gender, all_labels_gender)


def plot_curves(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(epochs, history["train_loss"], label="train total")
    axes[0].plot(epochs, history["val_loss"], label="val total")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, history["train_acc_lang"], label="train lang")
    axes[1].plot(epochs, history["val_acc_lang"], label="val lang")
    axes[1].plot(epochs, history["train_acc_gender"], label="train gender")
    axes[1].plot(epochs, history["val_acc_gender"], label="val gender")
    axes[1].set_title("Accuracy (MTL)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Saved curves to {path}")


def plot_confusion(labels, preds, class_names, path, title):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Saved {title} to {path}")


def main():
    set_seed(42)
    train_df, val_df, test_df, le_lang, le_gender = prepare_data()
    print("Train/Val/Test:", train_df.shape, val_df.shape, test_df.shape)
    print("Languages:", list(le_lang.classes_))
    print("Genders:", list(le_gender.classes_))

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    train_ds = AudioTextDataset(train_df, le_lang, le_gender, tokenizer)
    val_ds = AudioTextDataset(val_df, le_lang, le_gender, tokenizer)
    test_ds = AudioTextDataset(test_df, le_lang, le_gender, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    model = MTLCrossAttentionFusion(
        num_languages=len(le_lang.classes_),
        num_genders=len(le_gender.classes_),
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=5e-4, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

    val_window = deque(maxlen=3)
    best_val, best_state, best_epoch = 0.0, None, -1
    patience, min_delta, no_improve = 5, 1e-4, 0

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc_lang": [], "val_acc_lang": [],
        "train_acc_gender": [], "val_acc_gender": [],
    }
    epochs = 15

    for epoch in range(epochs):
        model.train()
        total_loss, correct_lang, correct_gender, total = 0.0, 0, 0, 0

        for batch in train_loader:
            spec = batch["spectrogram"].to(device)
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            lang_labels = batch["language_label"].to(device)
            gender_labels = batch["gender_label"].to(device)

            optimizer.zero_grad()
            logits_lang, logits_gender = model(spec, ids, mask)

            loss_lang = criterion(logits_lang, lang_labels)
            loss_gender = criterion(logits_gender, gender_labels)
            loss = loss_lang + ALPHA * loss_gender

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct_lang += (logits_lang.argmax(1) == lang_labels).sum().item()
            correct_gender += (logits_gender.argmax(1) == gender_labels).sum().item()
            total += lang_labels.size(0)

        tr_loss = total_loss / len(train_loader)
        tr_acc_lang = correct_lang / total
        tr_acc_gender = correct_gender / total

        (va_loss, va_acc_lang, va_acc_gender, *_ ) = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc_lang"].append(tr_acc_lang)
        history["val_acc_lang"].append(va_acc_lang)
        history["train_acc_gender"].append(tr_acc_gender)
        history["val_acc_gender"].append(va_acc_gender)

        # Early stopping по сумме двух accuracy 
        va_score = (va_acc_lang + va_acc_gender) / 2
        val_window.append(va_score)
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
              f"Train L:{tr_loss:.4f} Lang:{tr_acc_lang:.4f} Gen:{tr_acc_gender:.4f} | "
              f"Val Lang:{va_acc_lang:.4f} Gen:{va_acc_gender:.4f} | "
              f"Score {va_smooth:.4f} {flag}")

        scheduler.step()
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    model.load_state_dict(best_state)
    print(f"Best smoothed MTL score: {best_val:.4f} @ epoch {best_epoch}")

    (te_loss, te_acc_lang, te_acc_gender,
     te_preds_lang, te_labels_lang,
     te_preds_gender, te_labels_gender) = evaluate(model, test_loader, criterion, device)

    print(f"Test: loss={te_loss:.4f}")
    print(f"Test lang accuracy:   {te_acc_lang:.4f}")
    print(f"Test gender accuracy: {te_acc_gender:.4f}")

    # Визуализация
    plot_curves(history, PLOT_DIR / "mtl_training_curves.png")
    plot_confusion(te_labels_lang, te_preds_lang, list(le_lang.classes_),
                   PLOT_DIR / "mtl_confusion_lang.png", "Language confusion")
    plot_confusion(te_labels_gender, te_preds_gender, list(le_gender.classes_),
                   PLOT_DIR / "mtl_confusion_gender.png", "Gender confusion")

    torch.save({
        "model_state": model.state_dict(),
        "lang_classes": list(le_lang.classes_),
        "gender_classes": list(le_gender.classes_),
        "best_val": best_val,
        "best_epoch": best_epoch,
    }, CKPT_PATH)
    print(f"Checkpoint saved to {CKPT_PATH}")


if __name__ == "__main__":
    main()