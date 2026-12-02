import os

BASE = "/mnt/hot_store/ext_home/khodzhametova"
os.environ["HF_HOME"] = f"{BASE}/hf_cache"
os.environ["HF_HUB_CACHE"] = f"{BASE}/hf_cache/hub"
os.environ["TRANSFORMERS_CACHE"] = f"{BASE}/hf_cache/transformers"

from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

from model import CLSCrossAttentionFusion
from data import AudioTextDataset

CKPT_PATH = Path("checkpoints/cls_xattn.pt")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model = CLSCrossAttentionFusion(num_classes=len(ckpt["label_classes"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    return model, tokenizer, ckpt["label_classes"]


@torch.no_grad()
def predict(audio_path: str, text: str, model, tokenizer, classes):
    # Для одного примера соберём Dataset из одной строки
    df = pd.DataFrame([{"audio_path": audio_path, "text": text, "language": classes[0]}])
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder().fit(classes)
    ds = AudioTextDataset(df, le, tokenizer)
    batch = ds[0]

    spec = batch["spectrogram"].unsqueeze(0).to(device)
    ids = batch["input_ids"].unsqueeze(0).to(device)
    mask = batch["attention_mask"].unsqueeze(0).to(device)

    logits = model(spec, ids, mask)
    probs = torch.softmax(logits, dim=1)[0]
    pred_idx = probs.argmax().item()
    return classes[pred_idx], probs[pred_idx].item()


if __name__ == "__main__":
    model, tokenizer, classes = load_model()

    # Возьмём первый пример из CSV
    df = pd.read_csv("data/data.csv")
    row = df.iloc[0]
    label, prob = predict(row["audio_path"], row["text"], model, tokenizer, classes)

    print(f"True language: {row['language']}")
    print(f"Predicted:     {label} (confidence: {prob:.3f})")
    print(f"Text: {row['text'][:80]}...")