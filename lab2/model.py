import torch
import torch.nn as nn
from transformers import AutoModel


class AudioEncoder(nn.Module):
    """Маленькая CNN: мел-спектрограмма -> последовательность эмбеддингов."""
    def __init__(self, out_dim=768):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.proj = nn.Linear(128 * 16, out_dim)

    def forward(self, mel):
        x = self.conv(mel)
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, T, C * F)
        x = self.proj(x)
        return x


class MTLCrossAttentionFusion(nn.Module):
    """
    MTL: общий cross-attention энкодер + две головы:
    - language (4 класса)
    - gender (2 класса)
    """
    def __init__(self, num_languages=4, num_genders=2, freeze_text_encoder=True):
        super().__init__()
        self.audio_encoder = AudioEncoder(out_dim=768)
        self.text_encoder = AutoModel.from_pretrained("distilbert-base-uncased")

        if freeze_text_encoder:
            for p in self.text_encoder.parameters():
                p.requires_grad = False

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=768, num_heads=8, batch_first=True
        )
        self.norm = nn.LayerNorm(768)

        # Две головы (task-specific heads)
        self.language_head = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_languages),
        )
        self.gender_head = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_genders),
        )

    def forward(self, spectrogram, input_ids, attention_mask):
        audio_emb = self.audio_encoder(spectrogram)
        text_emb = self.text_encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state

        attended, _ = self.cross_attention(
            query=text_emb, key=audio_emb, value=audio_emb
        )
        attended = self.norm(attended)
        fused = attended.mean(dim=1)

        # Два выхода
        logits_lang = self.language_head(fused)
        logits_gender = self.gender_head(fused)
        return logits_lang, logits_gender