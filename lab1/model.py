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
            nn.MaxPool2d(2),                  # [B, 32, 64, 128]
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                  # [B, 64, 32, 64]
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),                  # [B, 128, 16, 32]
        )
        self.proj = nn.Linear(128 * 16, out_dim)  # сжимаем частоты в один вектор на каждый временной шаг

    def forward(self, mel):
        # mel: [B, 1, 128, 256]
        x = self.conv(mel)                    # [B, 128, 16, 32]
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, T, C * F)  # [B, 32, 128*16]
        x = self.proj(x)                      # [B, 32, out_dim]
        return x                              # [B, L_audio=32, D=768]


class CLSCrossAttentionFusion(nn.Module):
    """
    Промежуточное фузирование:
    Q = текстовые эмбеддинги, K = V = аудио-эмбеддинги.
    """
    def __init__(self, num_classes=4, freeze_text_encoder=True):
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
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, spectrogram, input_ids, attention_mask):
        # Аудио: [B, 1, 128, 256] -> [B, 32, 768]
        audio_emb = self.audio_encoder(spectrogram)

        # Текст: [B, 128] -> [B, 128, 768]
        text_emb = self.text_encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state

        # Cross-attention: Q=текст, K=V=аудио
        # key_padding_mask не нужен, у аудио нет паддинга
        attended, _ = self.cross_attention(
            query=text_emb, key=audio_emb, value=audio_emb
        )                                      # [B, 128, 768]
        attended = self.norm(attended)

        # Усредняем по текстовым токенам (или можно взять [CLS])
        fused = attended.mean(dim=1)           # [B, 768]
        return self.classifier(fused)          # [B, num_classes]