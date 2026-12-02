# Лабораторная работа 1: Промежуточное фузирование модальностей

## Задача  
Классификация языка по аудио + текстовой расшифровке.  
4 класса: en\_us, ru\_ru, de\_de, fr\_fr.  
Промежуточное фузирование через cross-attention: Q = текст, K = V = аудио.

## Данные

-   Датасет: FLEURS (Google)
    
-   4 языка × 50 примеров = 200 примеров
    
-   Каждый пример: .wav аудио + текстовая расшифровка + метка языка
    
-   Разбиение: 70/15/15 (train/val/test)
    

## Архитектура  
CLSCrossAttentionFusion:

-   AudioEncoder (CNN): мел-спектрограмма \[1, 128, 256\] -> последовательность эмбеддингов \[32, 768\]
    
-   DistilBERT (заморожен): текст -> \[128, 768\]
    
-   Cross-attention: Q = текст, K = V = аудио -> \[128, 768\]
    
-   LayerNorm -> mean pooling -> MLP-классификатор -> 4 класса
    

## Результаты

-   Best smoothed val: 1.0000 @ epoch 6
    
-   Test accuracy: 1.0000
    
-   Early stopping на 11-й эпохе (patience=5)
    

## Графики

-   plots/training\_curves.png — кривые loss и accuracy
    
-   plots/confusion\_matrix.png — матрица ошибок 

Почему 100% accuracy: задача синтетически простая (4 фонетически разных языка, чистые студийные записи FLEURS). Цель  — показать пайплайн фузирования, а не побить SOTA. Архитектура масштабируется на более сложные задачи (похожие языки, шумные данные).

## Запуск

Локально (виртуальное окружение):  
python3 -m venv .venv  
source .venv/bin/activate  
pip install -r requirements.txt  
python prepare\_data.py # скачать данные (200 примеров)  
python train.py # обучение + графики  
python inference.py # предсказание для одного примера

Docker:  
docker build -t lab-fusion .  
docker run --rm --gpus all  
\-v (pwd)/data:/app/data −v(pwd)/data:/app/data −v(pwd)/checkpoints:/app/checkpoints  
\-v $(pwd)/plots:/app/plots  
lab-fusion

Инференс:  
docker run --rm --gpus all  
\-v (pwd)/data:/app/data −v(pwd)/data:/app/data −v(pwd)/checkpoints:/app/checkpoints  
lab-fusion python inference.py

Примечание: на сервере, где выполнялась работа, Docker-сокет недоступен без sudo (пользователь не входит в группу docker). Поэтому обучение запускалось в .venv. Dockerfile и requirements.txt готовы для сборки на любой машине с Docker.

## Файлы  
prepare\_data.py — скачивание FLEURS и подготовка CSV  
data.py — AudioTextDataset (мел-спектрограмма + токенизация текста)  
model.py — CLSCrossAttentionFusion (cross-attention: Q=текст, K=V=аудио)  
train.py — обучение с early stopping, cosine annealing, визуализация  
inference.py — предсказание для одного примера  
requirements.txt — зависимости  
Dockerfile — воспроизводимая сборка  
.gitignore — исключения для Git

## Стек  
Python 3.12, PyTorch, TorchAudio, Transformers (DistilBERT), scikit-learn, matplotlib