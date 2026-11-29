import joblib

# Загрузка модели и векторизатора
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

test_file = r"X:\GPO\AI\test.txt"

with open(test_file, 'r', encoding='utf-8', errors='ignore') as f:
    code = f.read()

code_vec = vectorizer.transform([code])
prediction = model.predict(code_vec)[0]

if prediction == 1:
    print("Результат: unsafe (Уязвимость)")
else:
    print("Результат: safe (Чисто)")