import os
import pandas as pd
import numpy as np
import time
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

torch.set_num_threads(16) 

# Настройка стиля графиков
sns.set_style("whitegrid")
plt.rcParams['font.size'] = 12

# Пути к моделям
CODEBERT_PATH = r"X:\Python\hf_models\codebert_base"
CODEBERT_MLM_PATH = r"X:\Python\hf_models\codebert_mlm"
QWEN_PATH = r"X:\Python\hf_models\qwen_small"

# Загрузка данных
print("Загрузка данных…")
df = pd.read_csv('dataset.csv')

# Составление выборки из 1014 файлов
df_sample = df.sample(n=min(1014, len(df)), random_state=42)
X = df_sample['code'].tolist()
y = df_sample['label'].tolist()

# Деление на train/test (нужна только тестовая часть) 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def test_model(model_path, model_name):
    print(f"\nТестирование {model_name}...")
    start_time = time.time()
    
    # Загрузка токенизатора и модели
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path, dtype=torch.float32)
    model.eval()
    
    # Функция извлечения эмбеддингов
    def get_embeddings(texts):
        embeddings = []
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
            with torch.no_grad():
                outputs = model(**inputs)
            # Берем CLS-токен (первый токен)
            emb = outputs.last_hidden_state[:, 0, :].numpy().flatten()
            embeddings.append(emb)
        return np.array(embeddings)
    
    # Получение эмбеддингов
    X_train_emb = get_embeddings(X_train)
    X_test_emb = get_embeddings(X_test)
    
    # Обучение простой логистической регрессии на эмбеддингах (zero-shot подход)
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_emb, y_train)
    y_pred = clf.predict(X_test_emb)
    
    # Метрики
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    total_time = time.time() - start_time
    
    print(f"Accuracy: {acc:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"Время: {total_time:.2f}s")
    
    # Матрица ошибок
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['safe', 'unsafe'],
                yticklabels=['safe', 'unsafe'])
    plt.xlabel('Предсказано')
    plt.ylabel('Реально')
    plt.title(f'Матрица ошибок: {model_name}\nF1 = {f1:.3f}, Accuracy = {acc:.3f}')
    plt.tight_layout()
    plt.savefig(f'plot_{model_name}_confusion.png', dpi=150)
    plt.close()
    print(f"Сохранён plot_{model_name}_confusion.png")
    
    return {"Model": model_name, "Accuracy": acc, "F1": f1, "Time": total_time}

# Тестирование моделей
results = []


results.append(test_model(CODEBERT_PATH, "CodeBERT"))
results.append(test_model(QWEN_PATH, "Qwen"))
# results.append(test_model(CODEBERT_MLM_PATH, "CodeBERT_MLM"))

# Сохранение результата в CSV
results_df = pd.DataFrame(results)
results_df.to_csv('pretrained_results.csv', index=False)

print("\nРезультаты:")
print(results_df.to_string(index=False))
print("\nГотово. Все графики сохранены в папке.")