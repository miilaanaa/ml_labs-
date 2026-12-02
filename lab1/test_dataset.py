import pandas as pd
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer
from data import AudioTextDataset

df = pd.read_csv('data/data.csv')
le = LabelEncoder().fit(df['language'])
tok = AutoTokenizer.from_pretrained('distilbert-base-uncased')
ds = AudioTextDataset(df, le, tok)

print('Dataset size:', len(ds))
sample = ds[0]
for k, v in sample.items():
    print(k, v.shape if hasattr(v, 'shape') else v)