# -*- coding: utf-8 -*-
"""
Pipeline com Optuna para classificar imagens usando EfficientNetB0 (base congelada).
Compatível com TensorFlow >= 2.20 (Keras 3) e Python 3.13, sem ImageDataGenerator.

- Busca hiperparâmetros da cabeça densa (n_layers, units, activation, dropout)
- Validação K-Fold na objective do Optuna (tf.data)
- Treino final com melhores hiperparâmetros
- Métricas (accuracy, F1, ROC-AUC), matriz de confusão e gráficos
- Salva CSV com resultados + hiperparâmetros
"""

import os
import time
import json
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# =========================
# 🔧 Hiperparâmetros fixos
# =========================
EPOCHS = 100
KFOLDS = 5
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
EARLYSTOP_PATIENCE = 10
N_TRIALS = 20
SEED = 42
IMG_SIZE = (224, 224)
CSV_SAIDA = os.path.join(os.getcwd(), "resultados_optuna.csv")

# ==========================================
# ✅ Imports do TF/Keras e EfficientNetB0
# ==========================================
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)

# Use o Keras 3 (instalado com TF 2.20+)
from keras.applications import EfficientNetB0
from keras.applications.efficientnet import preprocess_input
from keras.layers import Input, Dense, Dropout, GlobalAveragePooling2D, Activation
from keras.models import Model
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping

# Optuna (pruner opcional)
import optuna
try:
    from optuna.integration import TFKerasPruningCallback
    HAS_PRUNER = True
except Exception:
    HAS_PRUNER = False

AUTOTUNE = tf.data.AUTOTUNE

# =========================
# 🔒 Reprodutibilidade
# =========================
def set_seed(seed=SEED):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)

set_seed(SEED)

# (opcional) GPU — sua máquina é CPU, mas não custa deixar
for g in tf.config.list_physical_devices('GPU'):
    try:
        tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass

# =====================================================
# 🔁  Monta DataFrame df (filename,class) a partir de uma pasta
#     Estrutura esperada: dadosTeste/ClasseA/*.jpg, dadosTeste/ClasseB/*.png, ...
# =====================================================
data_dir = 'dadosTeste'

filepaths, labels = [], []
for class_dir in os.listdir(data_dir):
    class_path = os.path.join(data_dir, class_dir)
    if os.path.isdir(class_path):
        for fname in os.listdir(class_path):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                filepaths.append(os.path.join(class_path, fname))
                labels.append(class_dir)

df = pd.DataFrame({'filename': filepaths, 'class': labels}).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
print(f"Total de imagens: {len(df)}")
print(f"Classes: {sorted(df['class'].unique())}")

# =====================================================
# 🧰 Utilitários: splits, mapeamentos e tf.data
# =====================================================
def split_train_test(df):
    """Split 70/30 estratificado."""
    return train_test_split(df, stratify=df['class'], test_size=0.3, random_state=SEED)

def build_label_maps(df_all):
    """Cria dicionários class->idx e idx->class a partir de TODO o dataset."""
    classes = sorted(df_all['class'].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    return class_to_idx, idx_to_class

# Camadas modernas de data augmentation
data_aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
], name="data_augmentation")

def _load_and_prep(path, label, num_classes, training):
    img = tf.io.read_file(path)
    # decode_image lida com jpg/png e desativa animações
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32)
    img = preprocess_input(img)  # EfficientNet preprocess
    if training:
        img = data_aug(img, training=True)
    if num_classes == 2:
        # binário => rótulo shape (1,) float32
        y = tf.cast(label, tf.float32)
        y = tf.expand_dims(y, -1)
    else:
        # multiclasse => one-hot
        y = tf.one_hot(tf.cast(label, tf.int32), depth=num_classes)
    return img, y

def make_dataset(df_part, class_to_idx, num_classes, batch_size, training):
    paths = df_part['filename'].values
    labels = df_part['class'].map(class_to_idx).values.astype(np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(df_part), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: _load_and_prep(p, y, num_classes, training),
                num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds

# =====================================================
# 🧱 Modelo
# =====================================================
def build_model(trial, num_classes, input_shape=(224, 224, 3)):
    """
    - EfficientNetB0 (ImageNet, include_top=False, congelada)
    - GAP + Dense(s) + Dropout (Optuna)
    - Saída: sigmoid (binária) ou softmax (multiclasse)
    """
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False

    n_layers = trial.suggest_int("n_layers", 1, 4)
    dropout = trial.suggest_float("dropout", 0.05, 0.30)
    activation = trial.suggest_categorical(
        "activation",
        ["relu", "selu", "elu", "tanh", "sigmoid", "softplus", "swish", "gelu", "softsign"]
    )
    units_choices = {
        1: [1024, 512],
        2: [512, 256],
        3: [256, 128, 64],
        4: [256, 128, 64],
    }

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(dropout)(x)

    if n_layers >= 1:
        u1 = trial.suggest_categorical("units_l1", units_choices[1])
        x = Dense(u1)(x); x = Activation(activation)(x); x = Dropout(dropout)(x)
    if n_layers >= 2:
        u2 = trial.suggest_categorical("units_l2", units_choices[2])
        x = Dense(u2)(x); x = Activation(activation)(x); x = Dropout(dropout)(x)
    if n_layers >= 3:
        u3 = trial.suggest_categorical("units_l3", units_choices[3])
        x = Dense(u3)(x); x = Activation(activation)(x); x = Dropout(dropout)(x)
    if n_layers >= 4:
        u4 = trial.suggest_categorical("units_l4", units_choices[4])
        x = Dense(u4)(x); x = Activation(activation)(x); x = Dropout(dropout)(x)

    if num_classes == 2:
        outputs = Dense(1, activation='sigmoid')(x)
        loss = 'binary_crossentropy'
    else:
        outputs = Dense(num_classes, activation='softmax')(x)
        loss = 'categorical_crossentropy'

    model = Model(inputs=base_model.input, outputs=outputs)
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss=loss, metrics=['accuracy'])
    return model

def get_callbacks(monitor="val_loss"):
    return [EarlyStopping(monitor=monitor, patience=EARLYSTOP_PATIENCE,
                          restore_best_weights=True, verbose=1)]

# =====================================================
# 🎯 Objective do Optuna (com K-Fold estratificado)
# =====================================================
def make_objective(trainval_df, class_to_idx, num_classes):
    def objective(trial):
        set_seed(SEED)
        kf = StratifiedKFold(n_splits=KFOLDS, shuffle=True, random_state=SEED)
        val_accuracies = []

        X = trainval_df['filename'].values
        y = trainval_df['class'].values

        for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y), start=1):
            print(f"\n==== Fold {fold}/{KFOLDS} (trial {trial.number}) ====")
            fold_train = trainval_df.iloc[tr_idx].reset_index(drop=True)
            fold_val   = trainval_df.iloc[va_idx].reset_index(drop=True)

            ds_train = make_dataset(fold_train, class_to_idx, num_classes, BATCH_SIZE, training=True)
            ds_val   = make_dataset(fold_val,   class_to_idx, num_classes, BATCH_SIZE, training=False)

            model = build_model(trial, num_classes, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))

            callbacks = get_callbacks("val_loss")
            if HAS_PRUNER:
                callbacks.append(TFKerasPruningCallback(trial, "val_loss"))

            history = model.fit(
                ds_train,
                validation_data=ds_val,
                epochs=EPOCHS,
                callbacks=callbacks,
                verbose=1
            )

            # Avaliação
            val_loss, val_acc = model.evaluate(ds_val, verbose=0)
            val_accuracies.append(val_acc)

            # Reporta para Optuna
            trial.report(float(np.mean(val_accuracies)), step=fold)
            if trial.should_prune():
                tf.keras.backend.clear_session()
                raise optuna.TrialPruned()

            tf.keras.backend.clear_session()

        mean_val_acc = float(np.mean(val_accuracies))
        print(f"\n>> Média de Val ACC (trial {trial.number}): {mean_val_acc:.4f}")
        return mean_val_acc  # maximizar
    return objective

# =====================================================
# 📈 Treino final + avaliação e gráficos
# =====================================================
def train_final_and_evaluate(best_params, trainval_df, test_df, class_to_idx, idx_to_class):
    print("\n===== Treinando modelo FINAL com melhores hiperparâmetros =====")
    num_classes = len(class_to_idx)

    # Dummy trial para reconstruir o modelo com best_params
    class DummyTrial:
        def __init__(self, params): self.params = params
        def suggest_int(self, name, low, high): return int(self.params[name])
        def suggest_float(self, name, low, high): return float(self.params[name])
        def suggest_categorical(self, name, choices): return self.params[name]

    dummy_trial = DummyTrial(best_params)
    model = build_model(dummy_trial, num_classes, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))

    # tf.data datasets
    ds_train = make_dataset(trainval_df, class_to_idx, num_classes, BATCH_SIZE, training=True)
    ds_test  = make_dataset(test_df,      class_to_idx, num_classes, BATCH_SIZE, training=False)

    callbacks = get_callbacks("val_loss")

    history = model.fit(
        ds_train,
        validation_data=ds_test,   # só p/ visualizar curva; avaliação oficial logo abaixo
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # =========================
    # 🔬 Avaliação no conjunto de teste
    # =========================
    y_prob = model.predict(ds_test, verbose=0)
    y_true = test_df['class'].map(class_to_idx).values

    if num_classes == 2:
        y_prob_bin = y_prob.reshape(-1)
        y_pred = (y_prob_bin >= 0.5).astype(int)
        y_true_oh = tf.keras.utils.to_categorical(y_true, num_classes=2)
        y_prob_mc = np.vstack([1 - y_prob_bin, y_prob_bin]).T
    else:
        y_pred = np.argmax(y_prob, axis=1)
        y_true_oh = tf.keras.utils.to_categorical(y_true, num_classes=num_classes)
        y_prob_mc = y_prob

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    try:
        roc_auc_macro = roc_auc_score(y_true_oh, y_prob_mc, average='macro', multi_class='ovr')
    except Exception:
        roc_auc_macro = np.nan

    cls_names = [idx_to_class[i] for i in range(num_classes)]
    cls_report = classification_report(y_true, y_pred, target_names=cls_names, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)

    print("\n===== MÉTRICAS FINAIS (TESTE) =====")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 (macro): {f1_macro:.4f} | F1 (weighted): {f1_weighted:.4f}")
    print(f"ROC-AUC (macro OVR): {roc_auc_macro:.4f}")
    print("\nRelatório por classe:")
    print(pd.DataFrame(cls_report).transpose())

    # =========================
    # 🖼️ Gráficos
    # =========================
    os.makedirs("outputs", exist_ok=True)

    # 1) Curvas de treino
    plt.figure()
    plt.plot(history.history.get('loss', []), label='loss')
    plt.plot(history.history.get('val_loss', []), label='val_loss')
    plt.xlabel('Épocas'); plt.ylabel('Loss'); plt.title('Curvas de Loss (treino/val)')
    plt.legend(); plt.tight_layout()
    plt.savefig("outputs/curva_loss.png", dpi=150)
    plt.show()

    plt.figure()
    plt.plot(history.history.get('accuracy', []), label='accuracy')
    plt.plot(history.history.get('val_accuracy', []), label='val_accuracy')
    plt.xlabel('Épocas'); plt.ylabel('Accuracy'); plt.title('Curvas de Accuracy (treino/val)')
    plt.legend(); plt.tight_layout()
    plt.savefig("outputs/curva_accuracy.png", dpi=150)
    plt.show()

    # 2) Matriz de confusão
    plt.figure()
    im = plt.imshow(cm, interpolation='nearest')
    plt.title('Matriz de Confusão')
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(cls_names))
    plt.xticks(tick_marks, cls_names, rotation=45, ha='right')
    plt.yticks(tick_marks, cls_names)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('Verdadeiro'); plt.xlabel('Predito')
    plt.tight_layout()
    plt.savefig("outputs/matriz_confusao.png", dpi=150)
    plt.show()

    # 3) ROC por classe
    try:
        plt.figure()
        for i, name in enumerate(cls_names):
            fpr, tpr, _ = roc_curve(y_true_oh[:, i], y_prob_mc[:, i])
            plt.plot(fpr, tpr, lw=1, label=f"ROC {name}")
        plt.plot([0, 1], [0, 1], linestyle='--', lw=1)
        plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('Curvas ROC (one-vs-rest)')
        plt.legend(loc='lower right', fontsize='small')
        plt.tight_layout()
        plt.savefig("outputs/roc_por_classe.png", dpi=150)
        plt.show()
    except Exception as e:
        print("Não foi possível plotar ROC por classe:", e)

    # =========================
    # 💾 Salvar CSV com métricas + hiperparâmetros
    # =========================
    result = {
        "Modelo": "EfficientNetB0 + cabeça densa (Optuna)",
        "Accuracy_test": acc,
        "F1_macro": f1_macro,
        "F1_weighted": f1_weighted,
        "ROC_AUC_macro": roc_auc_macro,
        "Classes": json.dumps(cls_names, ensure_ascii=False),
        "Best_Params": json.dumps(best_params, ensure_ascii=False),
        "Epochs": EPOCHS,
        "Batch_Size": BATCH_SIZE,
        "Learning_Rate": LEARNING_RATE,
        "Patience_ES": EARLYSTOP_PATIENCE,
        "KFolds_objective": KFOLDS,
        "Timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    df_out = pd.DataFrame([result])
    if os.path.exists(CSV_SAIDA):
        ant = pd.read_csv(CSV_SAIDA)
        df_out = pd.concat([ant, df_out], ignore_index=True)
    df_out.to_csv(CSV_SAIDA, index=False, encoding='utf-8')
    print(f"\n[OK] Resultados salvos em: {CSV_SAIDA}")

    return model, history, (y_true, y_pred, y_prob_mc, cls_names)

# =====================================================
# 🏃 Execução principal
# =====================================================
if __name__ == "__main__":
    if df.empty or not {'filename','class'}.issubset(df.columns):
        raise RuntimeError("O DataFrame 'df' precisa ter colunas 'filename' e 'class'.")

    # Split 70/30
    trainval_df, test_df = split_train_test(df)

    # Mapeamentos fixos para todo o pipeline
    class_to_idx, idx_to_class = build_label_maps(df)
    num_classes = len(class_to_idx)
    print("num_classes:", num_classes)

    # Optuna
    study = optuna.create_study(direction="maximize", study_name="efficientnetb0_head")
    objective = make_objective(trainval_df, class_to_idx, num_classes)
    print("\n===== Rodando Optuna =====")
    t0 = time.time()
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
    t1 = time.time()

    print("\n===== Melhor trial =====")
    print(f"Trial #{study.best_trial.number}")
    print(f"Value (Val ACC média KFold): {study.best_value:.5f}")
    print("Best params:")
    for k, v in study.best_trial.params.items():
        print(f"  - {k}: {v}")
    print(f"Tempo total de busca: {t1 - t0:.1f}s")

    # Treino final + avaliação
    best_params = study.best_trial.params
    model_final, history, eval_objs = train_final_and_evaluate(
        best_params, trainval_df, test_df, class_to_idx, idx_to_class
    )
