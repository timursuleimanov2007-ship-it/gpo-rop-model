import joblib

# Загрузка модели и векторизатора
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

test_file_1 = r"X:\GPO\AI\test_1.txt"

with open(test_file_1, 'r', encoding='utf-8', errors='ignore') as f:
    code = f.read()

code_vec = vectorizer.transform([code])
prediction = model.predict(code_vec)[0]

if prediction == 1:
    print("Результат: unsafe (Уязвимость)")
else:
    print("Результат: safe (Чисто)")


test_file_2 = r"X:\GPO\AI\test_2.txt"

with open(test_file_2, 'r', encoding='utf-8', errors='ignore') as f:
    code = f.read()

code_vec = vectorizer.transform([code])
prediction = model.predict(code_vec)[0]

if prediction == 1:
    print("Результат: unsafe (Уязвимость)")
else:
    print("Результат: safe (Чисто)")