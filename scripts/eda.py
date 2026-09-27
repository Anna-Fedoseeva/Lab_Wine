import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from pathlib import Path

Path("reports/lab1/plots").mkdir(parents=True, exist_ok=True)

df = pd.read_csv("data/raw/wine.csv")

# 1. Распределение классов
plt.figure(figsize=(6, 4))
ax = sns.countplot(x="target", data=df)

for container in ax.containers:
    ax.bar_label(container)

plt.title("Распределение классов Wine")
plt.savefig("reports/lab1/plots/class_distribution.png")
plt.close()

# 2. Корреляции
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Корреляции признаков")
plt.savefig("reports/LAB1/plots/correlation_heatmap.png")
plt.close()

# 3. Главный график проблемы - ДО масштабирования
features = df.drop(columns=["target"])

plt.figure(figsize=(14, 6))
sns.boxplot(data=features)
plt.xticks(rotation=90)
plt.title("Признаки до масштабирования")
plt.tight_layout()
plt.savefig("reports/lab1/plots/before_scaling.png")
plt.close()

# 4. После StandardScaler
scaler = StandardScaler()
scaled = pd.DataFrame(scaler.fit_transform(features), columns=features.columns)

plt.figure(figsize=(14, 6))
sns.boxplot(data=scaled)
plt.xticks(rotation=90)
plt.title("Признаки после StandardScaler")
plt.tight_layout()
plt.savefig("reports/lab1/plots/after_scaling.png")
plt.close()

print("Графики сохранены")
