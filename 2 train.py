import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib

# 1. Загрузка данных
df = pd.read_csv('dataset.csv')
X = df['code']
y = df['label']

# 2. Создание пайплайна: TF-IDF + GradientBoosting
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
    ('model', GradientBoostingClassifier(n_estimators=100, random_state=42))
])

# 3. 5-кратная стратифицированная кросс-валидация
print("Запуск 5-кратной стратифицированной кросс-валидации для GradientBoosting.")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_validate(
    pipeline, X, y, cv=cv,
    scoring=['accuracy', 'precision', 'recall', 'f1'],
    return_train_score=False,
    n_jobs=-1
)

print(f"Средняя точность (Accuracy): {np.mean(scores['test_accuracy']):.4f} ± {np.std(scores['test_accuracy']):.4f}")
print(f"Средняя точность (Precision): {np.mean(scores['test_precision']):.4f}")
print(f"Средняя полнота (Recall): {np.mean(scores['test_recall']):.4f}")
print(f"Средняя F1-мера: {np.mean(scores['test_f1']):.4f} ± {np.std(scores['test_f1']):.4f}")

# 4. Обучение финальной модели на всех данных
print("Обучение финальной модели на всех данных.")

pipeline.fit(X, y)

# 5. Сохранение модели и векторизатора
joblib.dump(pipeline.named_steps['model'], 'model.pkl')
joblib.dump(pipeline.named_steps['tfidf'], 'vectorizer.pkl')
print("Модель и векторизатор сохранены в файлы model.pkl и vectorizer.pkl.")

# 6. Проверка на отложенной выборке (для отчёта)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

print("Отчёт на отложенной выборке (20%).")
print(f"Точность (Accuracy): {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred, target_names=['safe', 'unsafe']))