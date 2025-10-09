import os
import pandas as pd

# Caminho da base de dados
data_dir = 'dadosTeste'

# Lista de imagens e classes
filepaths = []
labels = []

for class_dir in os.listdir(data_dir):
    class_path = os.path.join(data_dir, class_dir)
    if os.path.isdir(class_path):
        for fname in os.listdir(class_path):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                filepaths.append(os.path.join(class_path, fname))
                labels.append(class_dir)

# Criar DataFrame
df = pd.DataFrame({
    'filename': filepaths,
    'class': labels
})

print(f"Total de imagens: {len(df)}")
print(f"Classes encontradas: {df['class'].unique()}")