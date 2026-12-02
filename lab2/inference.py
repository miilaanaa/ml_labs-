import os

BASE = "/mnt/hot_store/ext_home/khodzhametova"
os.environ["HF_HOME"] = f"{BASE}/hf_cache"
os.environ["HF_HUB_CACHE"] = f"{BASE}/hf_cache/hub"
os.environ["TRANSFORMERS_CACHE"] = f"{BASE}/hf_cache/transformers"

from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

from model import MTLCrossAttentionFusion
from data import AudioTextDataset
from sklearn.preprocessing import LabelEncoder

CKPT_PATH = Path("checkpoints/mtl_xattn.pt")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model = MTLCrossAttentionFusion(
        num_languages=len(ckpt["lang_classes"]),
        num_genders=len(ckpt["gender_classes"]),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    return model, tokenizer, ckpt["lang_classes"], ckpt["gender_classes"]


@torch.no_grad()
def predict(audio_path: str, text: str, model, tokenizer, lang_classes, gender_classes):
    df = pd.DataFrame([{"audio_path": audio_path, "text": text,
                        "language": lang_classes[0], "gender": gender_classes[0]}])
    le_lang = LabelEncoder().fit(lang_classes)
    le_gender = LabelEncoder().fit(gender_classes)
    ds = AudioTextDataset(df, le_lang, le_gender, tokenizer)
    batch = ds[0]

    spec = batch["spectrogram"].unsqueeze(0).to(device)
    ids = batch["input_ids"].unsqueeze(0).to(device)
    mask = batch["attention_mask"].unsqueeze(0).to(device)

    logits_lang, logits_gender = model(spec, ids, mask)

    probs_lang = torch.softmax(logits_lang, dim=1)[0]
    probs_gender = torch.softmax(logits_gender, dim=1)[0]

    pred_lang = lang_classes[probs_lang.argmax().item()]
    pred_gender = gender_classes[probs_gender.argmax().item()]

    return (pred_lang, probs_lang.max().item(),
            pred_gender, probs_gender.max().item())


if __name__ == "__main__":
    model, tokenizer, lang_classes, gender_classes = load_model()

    df = pd.read_csv("data/data.csv")
    row = df.iloc[0]
    pred_lang, conf_lang, pred_gender, conf_gender = predict(
        row["audio_path"], row["text"], model, tokenizer, lang_classes, gender_classes
    )

    print(f"True language: {row['language']}")
    print(f"Predicted language: {pred_lang} (confidence: {conf_lang:.3f})")
    print(f"True gender: {row['gender']}")
    print(f"Predicted gender: {pred_gender} (confidence: {conf_gender:.3f})")
    print(f"Text: {row['text'][:80]}...")