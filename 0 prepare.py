import os
import pandas as pd

DATASET_PATH = r"X:\GPO\AI\Dataset (Old, 1014)"

data = []

for label in ['safe', 'unsafe']:
    label_path = os.path.join(DATASET_PATH, label)
    
    for root, dirs, files in os.walk(label_path):
        for file in files:
            if file.endswith('.txt'):
                file_path = os.path.join(root, file)
                
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                
                data.append({
                    'code': content,
                    'label': 0 if label == 'safe' else 1,
                    'architecture': root.split(os.sep)[-1]
                })

df = pd.DataFrame(data)
df.to_csv('dataset.csv', index=False)
print(f"Собрано файлов: {len(df)}")
print(df['label'].value_counts())