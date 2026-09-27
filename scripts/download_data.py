from sklearn.datasets import load_wine
import pandas as pd
from pathlib import Path

Path("../data/raw").mkdir(parents=True, exist_ok=True)

wine = load_wine(as_frame=True)

df = wine.frame

print("Размер датасета:", df.shape)

df.to_csv("data/raw/wine.csv", index=False)

print("Файл сохранён: data/raw/wine.csv")
