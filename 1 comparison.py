import pandas as pd
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline



sns.set_style("whitegrid")
plt.rcParams['font.size'] = 12

# 1. Загрузка данных
df = pd.read_csv('dataset.csv')
X = df['code']
y = df['label']





# 2. Векторизатор
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)









# 3. Список моделей
models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    "LinearSVC": LinearSVC(random_state=42, class_weight='balanced', max_iter=5000),
    "MultinomialNB": MultinomialNB(),
    "KNeighbors": KNeighborsClassifier(n_neighbors=5)
}







# 5-кратная стратифицированная кросс-валидация
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []

for name, model in models.items():
    print(f"\nМодель: {name} (5-fold CV)")
    
    # Пайплайн
    pipeline = Pipeline([
        ('tfidf', vectorizer),
        ('model', model)
    ])
    
    start_time = time.time()
    scores = cross_validate(
        pipeline, X, y, cv=cv,
        scoring=['accuracy', 'precision', 'recall', 'f1'],
        return_train_score=False,
        n_jobs=-1 # Все ядра
    )
    total_time = time.time() - start_time






    
    # Усредняем метрики по 5 фолдам
    acc_mean = np.mean(scores['test_accuracy'])
    acc_std = np.std(scores['test_accuracy'])
    prec_mean = np.mean(scores['test_precision'])
    rec_mean = np.mean(scores['test_recall'])
    f1_mean = np.mean(scores['test_f1'])
    f1_std = np.std(scores['test_f1'])
    
    print(f"Accuracy:  {acc_mean:.4f} ± {acc_std:.4f}")
    print(f"Precision: {prec_mean:.4f}")
    print(f"Recall:    {rec_mean:.4f}")
    print(f"F1:        {f1_mean:.4f} ± {f1_std:.4f}")
    print(f"Total CV Time: {total_time:.2f}s")









    
    # Сохранение в общую таблицу
    results.append({
        "Model": name,
        "Accuracy": acc_mean,
        "Accuracy_std": acc_std,
        "Precision": prec_mean,
        "Recall": rec_mean,
        "F1": f1_mean,
        "F1_std": f1_std,
        "Train Time (s)": round(total_time, 6)
    })
    










    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)
    
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['safe', 'unsafe'],
                yticklabels=['safe', 'unsafe'])
    plt.xlabel('Предсказано')
    plt.ylabel('Реально')
    plt.title(f'Матрица ошибок: {name}\nF1 (CV) = {f1_mean:.3f}, Accuracy (CV) = {acc_mean:.3f}')
    plt.tight_layout()
    plt.savefig(f'plot_{name}_confusion.png', dpi=150)
    plt.close()
    print(f"Сохранён plot_{name}_confusion.png")

# 5. Итоговая таблица
results_df = pd.DataFrame(results).sort_values("F1", ascending=False)
results_df.to_csv('model_comparison_cv.csv', index=False)









print(results_df[['Model', 'Accuracy', 'F1', 'F1_std', 'Train Time (s)']].to_string(index=False))




# 6. Общий график F1 (с погрешностью)
plt.figure(figsize=(10, 6))
colors = ['#2ecc71' if x == results_df['F1'].max() else '#3498db' for x in results_df['F1']]
bars = plt.barh(results_df['Model'], results_df['F1'], xerr=results_df['F1_std'], color=colors, capsize=5)
plt.xlabel('F1-score (усреднено по 5 фолдам)')
plt.title('Сравнение моделей по F1-score (с погрешностью)')
plt.xlim(0, 1.0)
for bar, val in zip(bars, results_df['F1']):
    plt.text(val + 0.04, bar.get_y() + bar.get_height()/2, f'{val:.3f}', va='center')
plt.tight_layout()
plt.savefig('plot_f1_comparison.png', dpi=150)
plt.close()
print("\nСохранён plot_f1_comparison.png")








# 7. Общий график времени
plt.figure(figsize=(10, 6))
colors = ['#e74c3c' if x == results_df['Train Time (s)'].max() else '#3498db' for x in results_df['Train Time (s)']]
bars = plt.barh(results_df['Model'], results_df['Train Time (s)'], color=colors)
plt.xlabel('Время кросс-валидации (секунды)')
plt.title('Время обучения моделей (5-fold CV)')
for bar, val in zip(bars, results_df['Train Time (s)']):
    plt.text(val + 0.01, bar.get_y() + bar.get_height()/2, f'{val:.2f}s', va='center')
plt.tight_layout()
plt.savefig('plot_time_comparison.png', dpi=150)
plt.close()
print("Сохранён plot_time_comparison.png")