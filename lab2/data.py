from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder

# Параметры мел-спектрограммы
SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512
MAX_TIME = 256  # фиксированная длина по времени


class AudioTextDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_encoder_lang: LabelEncoder,
                 label_encoder_gender: LabelEncoder, tokenizer):
        self.df = df.reset_index(drop=True)
        self.label_encoder_lang = label_encoder_lang
        self.label_encoder_gender = label_encoder_gender
        self.tokenizer = tokenizer

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
        )

    def __len__(self):
        return len(self.df)

    def _load_audio(self, path: str) -> torch.Tensor:
        waveform, sr = torchaudio.load(path)
        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        mel = self.mel_transform(waveform)
        mel = torch.log(mel + 1e-6)
        if mel.shape[-1] < MAX_TIME:
            pad = MAX_TIME - mel.shape[-1]
            mel = torch.nn.functional.pad(mel, (0, pad))
        else:
            mel = mel[..., :MAX_TIME]
        return mel

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        mel = self._load_audio(row["audio_path"])
        text_inputs = self.tokenizer(
            row["text"], padding="max_length", truncation=True,
            max_length=128, return_tensors="pt",
        )
        lang_label = self.label_encoder_lang.transform([row["language"]])[0]
        gender_label = self.label_encoder_gender.transform([str(row["gender"])])[0]
        return {
            "spectrogram": mel,
            "input_ids": text_inputs["input_ids"].squeeze(0),
            "attention_mask": text_inputs["attention_mask"].squeeze(0),
            "language_label": torch.tensor(lang_label, dtype=torch.long),
            "gender_label": torch.tensor(gender_label, dtype=torch.long),
        }