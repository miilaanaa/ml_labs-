# Лабораторная работа 2: Multi-Task Learning (MTL) с фузированием модальностей

## Задача
Одна модель решает **две задачи одновременно**:
1. **Классификация языка** (4 класса: `en_us`, `ru_ru`, `de_de`, `fr_fr`)
2. **Классификация пола говорящего** (2 класса: `0`, `1`)

Используется **промежуточное фузирование** через cross-attention (Q = текст, K = V = аудио) и **Hard Parameter Sharing**: общий энкодер + две task-specific головы.

## Данные
- Датасет: [FLEURS](https://huggingface.co/datasets/google/fleurs) (Google)
- 4 языка × 50 примеров = **200 примеров**
- Каждый пример: `.wav` аудио + текстовая расшифровка + метка языка + метка пола
- Разбиение: 70/15/15 (train/val/test)

## Архитектура
`MTLCrossAttentionFusion`:
- **AudioEncoder** (CNN): мел-спектрограмма `[1, 128, 256]` → `[32, 768]`
- **DistilBERT** (заморожен): текст → `[128, 768]`
- **Cross-attention**: Q = текст, K = V = аудио → `[128, 768]`
- LayerNorm → mean pooling → `fused` `[768]`
- **Общие слои:** AudioEncoder + DistilBERT + Cross-attention 
- **Две головы:**
  - `language_head`: `768 → 256 → 4` 
  - `gender_head`: `768 → 256 → 2` 

## Функция потерь
`Loss = Loss_language + α · Loss_gender`, где `α = 1.0`.

## Результаты
- **Test language accuracy: 1.0000**
- **Test gender accuracy: 0.6667** 
- Best smoothed MTL score: 0.8389 @ epoch 6
- Early stopping на 11-й эпохе (patience=5)

### Графики
- `plots/mtl_training_curves.png` — loss и accuracy для обеих задач
- `plots/mtl_confusion_lang.png` — confusion matrix для языка
- `plots/mtl_confusion_gender.png` — confusion matrix для пола

> **Почему gender 66.7%:** данных мало (~70 примеров на каждый пол), аудио-энкодер маленький. Но точность выше случайной (50%), что подтверждает: модель извлекает полезные признаки и для второй задачи. 

## Запуск

### Локально
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python prepare_data.py   # скачать данные 
python train.py          # обучение MTL
python inference.py      # предсказание для одного примера
Docker
bash
docker build -t lab-mtl .
docker run --rm --gpus all \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/checkpoints:/app/checkpoints \
  -v $(pwd)/plots:/app/plots \
  lab-mtl
Примечание: на сервере, где выполнялась работа, Docker-сокет недоступен без sudo. Обучение запускалось в .venv. Dockerfile и requirements.txt готовы для сборки на любой машине с Docker.
```

### Файлы
- `prepare_data.py — скачивание FLEURS и подготовка CSV`
- `data.py — AudioTextDataset `
- `model.py — MTLCrossAttentionFusion (две головы)`

- `train.py — обучение с суммой потерь, early stopping, визуализация`

- `inference.py — предсказание двух задач`

- `requirements.txt — зависимости`

- `Dockerfile — воспроизводимая сборка`

### Стек
Python 3.12, PyTorch, TorchAudio, Transformers (DistilBERT), scikit-learn, matplotlib