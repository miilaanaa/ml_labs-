import os

# Перенаправляем кэш Hugging Face на hot_store
BASE = "/mnt/hot_store/ext_home/khodzhametova"
os.environ["HF_HOME"] = f"{BASE}/hf_cache"
os.environ["HF_HUB_CACHE"] = f"{BASE}/hf_cache/hub"
os.environ["TRANSFORMERS_CACHE"] = f"{BASE}/hf_cache/transformers"
os.environ["HF_DATASETS_CACHE"] = f"{BASE}/hf_cache/datasets"
os.environ["TMPDIR"] = f"{BASE}/tmp"
os.environ["XDG_CACHE_HOME"] = f"{BASE}/.cache"

from pathlib import Path

import pandas as pd
from datasets import load_dataset
import soundfile as sf

Path(f"{BASE}/hf_cache").mkdir(parents=True, exist_ok=True)
Path(f"{BASE}/tmp").mkdir(parents=True, exist_ok=True)
Path(f"{BASE}/.cache").mkdir(parents=True, exist_ok=True)

LANGUAGES = ["en_us", "ru_ru", "de_de", "fr_fr"]
N_PER_LANG = 50

DATA_DIR = Path("data")
AUDIO_DIR = DATA_DIR / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

rows = []

for lang in LANGUAGES:
    print(f"Загрузка {lang} (streaming)...")
    ds = load_dataset(
        "google/fleurs", lang,
        split="train",
        streaming=True,
    )
    for i, ex in enumerate(ds):
        if i >= N_PER_LANG:
            break
        audio = ex["audio"]
        audio_path = AUDIO_DIR / f"{lang}_{i}.wav"
        sf.write(audio_path, audio["array"], audio["sampling_rate"])
        rows.append({
            "audio_path": str(audio_path),
            "text": ex["transcription"],
            "language": lang,
            "gender": ex["gender"],   
        })

df = pd.DataFrame(rows)
df.to_csv(DATA_DIR / "data.csv", index=False)
print(f"Готово: {len(df)} примеров, сохранено в {DATA_DIR / 'data.csv'}")