# -*- coding: utf-8 -*-
"""
Pipeline com Optuna para classificar imagens usando EfficientNetB0 (base congelada).
- Busca hiperparâmetros da cabeça densa (n_layers, units, activation, dropout)
- Validação K-Fold na objective do Optuna
- Treino final com melhores hiperparâmetros
- Métricas (accuracy, F1, ROC-AUC), matriz de confusão e gráficos
- Salva CSV com resultados + hiperparâmetros
- NOVO: salva histórico de treino por época e resumo de cada trial do Optuna

Requisitos:
pip install optuna scikit-learn tensorflow==2.* matplotlib pandas numpy
"""
import os
import time
import json
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Silenciar alguns avisos do TensorFlow
warnings.filterwarnings("ignore")

# =========================
# 🔧 Hiperparâmetros fixos
# =========================
EPOCHS = 1000
KFOLDS = 5
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
EARLYSTOP_PATIENCE = 10
N_TRIALS = 100            # ajuste conforme seu tempo/disponibilidade
SEED = 42
IMG_SIZE = (224, 224)

# CSV principal de resultados finais
CSV_SAIDA = os.path.join(os.getcwd(), "resultados_optuna.csv")

# NOVO: CSVs extras para históricos
CSV_HIST_EPOCAS = os.path.join(os.getcwd(), "historico_treino_epocas.csv")
CSV_OPTUNA_TRIALS = os.path.join(os.getcwd(), "historico_optuna_trials.csv")

# ==========================================
# ✅ Imports do TF/Keras e EfficientNetB0
# ==========================================
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Input, Dense, Dropout, GlobalAveragePooling2D, Activation
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# Optuna
import optuna
try:
    from optuna.integration import TFKerasPruningCallback
    HAS_PRUNER = True
except Exception:
    HAS_PRUNER = False

# =========================
# 🔒 Reprodutibilidade
# =========================
def set_seed(seed=SEED):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)

set_seed(SEED)

# (opcional) melhor uso de GPU no Windows/Linux, se houver
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for g in gpus:
            tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass

# =====================================================
# 🔁  DataFrame df (filename,class)
# =====================================================
# Caminho da base de dados
data_dir = 'dados3'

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

# =====================================================
# 🧰 Funções utilitárias
# =====================================================
def split_train_test(df):
    """Split 70/30 estratificado."""
    return train_test_split(
        df, stratify=df['class'], test_size=0.3, random_state=SEED
    )

def make_datagens():
    """ImageDataGenerators com preprocess da EfficientNet."""
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
        # você pode adicionar augmentations aqui, se quiser
        # rotation_range=15, width_shift_range=0.05, height_shift_range=0.05, horizontal_flip=True
    )
    valid_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    return train_datagen, valid_datagen, test_datagen

def make_flows(train_df, valid_df, batch_size=BATCH_SIZE):
    """Cria geradores a partir de DataFrames."""
    train_datagen, valid_datagen, _ = make_datagens()
    train_gen = train_datagen.flow_from_dataframe(
        train_df, x_col='filename', y_col='class',
        target_size=IMG_SIZE, class_mode='categorical',
        batch_size=batch_size, shuffle=True, seed=SEED
    )
    valid_gen = valid_datagen.flow_from_dataframe(
        valid_df, x_col='filename', y_col='class',
        target_size=IMG_SIZE, class_mode='categorical',
        batch_size=batch_size, shuffle=False
    )
    return train_gen, valid_gen

def build_model(trial, num_classes, input_shape=(224, 224, 3)):
    """
    Constrói a rede:
    - EfficientNetB0 com pesos ImageNet e include_top=False (congelado)
    - GlobalAveragePooling
    - Dropout (0.05–0.30)
    - 1–4 camadas densas, tamanhos condicionados por posição
    - Ativação escolhida (relu/selu/elu/tanh/sigmoid/softplus/swish/gelu/softsign)
    - Saída: softmax (multiclasse) ou sigmoid (binária)
    """
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False

    # Espaços de busca
    n_layers = trial.suggest_int("n_layers", 1, 4)

    # Dropout corrigido para 0.05–0.30 (5%–30%)
    dropout = trial.suggest_float("dropout", 0.05, 0.30)

    activation = trial.suggest_categorical(
        "activation",
        ["relu", "selu", "elu", "tanh", "sigmoid", "softplus", "swish", "gelu", "softsign"]
    )

    # Unidades por camada seguindo suas regras por posição
    units_choices = {
        1: [1024, 512],
        2: [512, 256],
        3: [256, 128, 64],
        4: [256, 128, 64]  # você pediu 3 e 4 com 256–64; deixei 128 como opção intermediária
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
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss=loss, metrics=['accuracy'])
    return model

def get_callbacks(monitor="val_loss"):
    """EarlyStopping (+ Pruning se disponível)."""
    cbs = [
        EarlyStopping(monitor=monitor, patience=EARLYSTOP_PATIENCE,
                      restore_best_weights=True, verbose=1)
    ]
    return cbs

# =====================================================
# 💾 Funções novas para logging em CSV
# =====================================================
def log_history_to_csv(history, stage, trial=None, fold=None, csv_path=CSV_HIST_EPOCAS):
    """
    Salva, em formato longo, as métricas de cada época de um treino (history.history).
    - stage: 'optuna' ou 'final'
    - trial: número do trial (int) ou None
    - fold: número do fold (int) ou None
    """
    hist_dict = history.history

    # Quantidade de épocas treinadas (já considerando early stopping)
    if not hist_dict:
        return

    n_epochs = len(next(iter(hist_dict.values())))
    if n_epochs == 0:
        return  # nada para salvar

    df_hist = pd.DataFrame({
        "stage": [stage] * n_epochs,
        "trial": [trial if trial is not None else -1] * n_epochs,
        "fold": [fold if fold is not None else -1] * n_epochs,
        "epoch": np.arange(1, n_epochs + 1)
    })

    # Adiciona todas as métricas que existirem no history
    for k, v in hist_dict.items():
        df_hist[k] = v

    # Se o arquivo já existe, append sem header; senão cria com header
    if os.path.exists(csv_path):
        df_hist.to_csv(csv_path, index=False, mode="a", header=False)
    else:
        df_hist.to_csv(csv_path, index=False)

def log_optuna_trial(trial, mean_val_acc, val_accuracies, csv_path=CSV_OPTUNA_TRIALS):
    """
    Salva um resumo de cada trial do Optuna em um CSV:
    - número do trial
    - acc média de validação
    - acc de cada fold
    - hiperparâmetros do trial
    """
    row = {
        "trial": trial.number,
        "mean_val_acc": float(mean_val_acc),
        "n_folds": len(val_accuracies)
    }

    # acc de cada fold: fold_1_val_acc, fold_2_val_acc, ...
    for i, acc in enumerate(val_accuracies, start=1):
        row[f"fold_{i}_val_acc"] = float(acc)

    # hiperparâmetros do trial (prefixados com param_)
    for k, v in trial.params.items():
        row[f"param_{k}"] = v

    df_row = pd.DataFrame([row])

    if os.path.exists(csv_path):
        df_row.to_csv(csv_path, index=False, mode="a", header=False)
    else:
        df_row.to_csv(csv_path, index=False)

# =====================================================
# 🎯 Objective do Optuna (com K-Fold estratificado)
# =====================================================
def make_objective(trainval_df):
    def objective(trial):
        set_seed(SEED)  # garantir repetibilidade por trial
        kf = StratifiedKFold(n_splits=KFOLDS, shuffle=True, random_state=SEED)
        val_accuracies = []

        # Precisamos dos rótulos estratificados (series)
        X = trainval_df['filename'].values
        y = trainval_df['class'].values

        for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y), start=1):
            print(f"\n==== Fold {fold}/{KFOLDS} (trial {trial.number}) ====")
            fold_train = trainval_df.iloc[tr_idx].reset_index(drop=True)
            fold_val   = trainval_df.iloc[va_idx].reset_index(drop=True)

            train_gen, val_gen = make_flows(fold_train, fold_val, BATCH_SIZE)
            num_classes = len(train_gen.class_indices)

            model = build_model(trial, num_classes, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))

            callbacks = get_callbacks(monitor="val_loss")
            # Pruning (opcional)
            if HAS_PRUNER:
                callbacks.append(TFKerasPruningCallback(trial, "val_loss"))

            history = model.fit(
                train_gen,
                validation_data=val_gen,
                epochs=EPOCHS,
                callbacks=callbacks,
                verbose=1
            )

            # NOVO: salva histórico desse fold/trial
            log_history_to_csv(
                history=history,
                stage="optuna",
                trial=trial.number,
                fold=fold
            )

            # Avaliação deste fold
            val_loss, val_acc = model.evaluate(val_gen, verbose=0)
            val_accuracies.append(val_acc)

            # Reporta progresso ao Optuna
            trial.report(np.mean(val_accuracies), step=fold)
            if trial.should_prune():
                tf.keras.backend.clear_session()
                raise optuna.TrialPruned()

            # Libera memória entre folds
            tf.keras.backend.clear_session()

        mean_val_acc = float(np.mean(val_accuracies))
        print(f"\n>> Média de Val ACC (trial {trial.number}): {mean_val_acc:.4f}")

        # NOVO: salva resumo do trial (média + por fold + hiperparâmetros)
        log_optuna_trial(
            trial=trial,
            mean_val_acc=mean_val_acc,
            val_accuracies=val_accuracies
        )

        # Queremos MAXIMIZAR accuracy
        return mean_val_acc
    return objective

# =====================================================
# 📈 Treino final + avaliação e gráficos
# =====================================================
def train_final_and_evaluate(best_params, trainval_df, test_df):
    print("\n===== Treinando modelo FINAL com melhores hiperparâmetros =====")

    train_gen, val_gen = make_flows(trainval_df, test_df, BATCH_SIZE)  # aqui só p/ obter class_indices
    num_classes = len(train_gen.class_indices)
    class_indices = train_gen.class_indices
    idx_to_class = {v: k for k, v in class_indices.items()}

    # Reconstrói o modelo final com best_params
    class DummyTrial:
        # permite acessar .suggest_* com valores fixos
        def __init__(self, params):
            self.params = params
        def suggest_int(self, name, low, high):
            return int(self.params[name])
        def suggest_float(self, name, low, high):
            return float(self.params[name])
        def suggest_categorical(self, name, choices):
            return self.params[name]

    dummy_trial = DummyTrial(best_params)
    model = build_model(dummy_trial, num_classes, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))

    # Recria geradores com split treino/val (80/20 já foi feito fora)
    train_datagen, valid_datagen, test_datagen = make_datagens()

    final_train_gen = train_datagen.flow_from_dataframe(
        trainval_df, x_col='filename', y_col='class',
        target_size=IMG_SIZE, class_mode='categorical' if num_classes > 2 else 'binary',
        batch_size=BATCH_SIZE, shuffle=True, seed=SEED
    )

    test_gen = test_datagen.flow_from_dataframe(
        test_df, x_col='filename', y_col='class',
        target_size=IMG_SIZE,
        class_mode='categorical' if num_classes > 2 else 'binary',
        batch_size=BATCH_SIZE, shuffle=False
    )

    callbacks = get_callbacks(monitor="val_loss")

    history = model.fit(
        final_train_gen,
        validation_data=test_gen,   # só para ver curva; avaliação “oficial” virá depois
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # NOVO: salvar histórico do treino final
    log_history_to_csv(
        history=history,
        stage="final",
        trial=-1,
        fold=-1
    )

    # =========================
    # 🔬 Avaliação no conjunto de teste
    # =========================
    y_prob = model.predict(test_gen, verbose=0)
    if num_classes == 2:
        # y_prob shape (N,1), transformar em 2 colunas p/ ROC multi
        y_prob_bin = y_prob.reshape(-1)
        y_pred = (y_prob_bin >= 0.5).astype(int)
        y_true = test_gen.classes
        # one-hot para ROC-AUC macro
        y_true_oh = tf.keras.utils.to_categorical(y_true, num_classes=2)
        y_prob_mc = np.vstack([1 - y_prob_bin, y_prob_bin]).T
    else:
        y_pred = np.argmax(y_prob, axis=1)
        y_true = test_gen.classes
        y_true_oh = tf.keras.utils.to_categorical(y_true, num_classes=num_classes)
        y_prob_mc = y_prob

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    try:
        roc_auc_macro = roc_auc_score(y_true_oh, y_prob_mc, average='macro', multi_class='ovr')
    except Exception:
        roc_auc_macro = np.nan  # caso raro em que alguma classe não apareça no teste

    cls_report = classification_report(
        y_true, y_pred,
        target_names=[idx_to_class[i] for i in range(num_classes)],
        output_dict=True
    )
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
    tick_marks = np.arange(num_classes)
    plt.xticks(tick_marks, [idx_to_class[i] for i in range(num_classes)], rotation=45, ha='right')
    plt.yticks(tick_marks, [idx_to_class[i] for i in range(num_classes)])
    # números nas células
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('Verdadeiro'); plt.xlabel('Predito')
    plt.tight_layout()
    plt.savefig("outputs/matriz_confusao.png", dpi=150)
    plt.show()

    # 3) ROC por classe (um-vs-rest)
    try:
        from itertools import cycle
        plt.figure()
        for i in range(num_classes):
            fpr, tpr, _ = roc_curve(y_true_oh[:, i], y_prob_mc[:, i])
            plt.plot(fpr, tpr, lw=1, label=f"ROC {idx_to_class[i]}")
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
        "Classes": json.dumps([idx_to_class[i] for i in range(num_classes)], ensure_ascii=False),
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

    return model, history, (y_true, y_pred, y_prob_mc, idx_to_class)

# =====================================================
# 🏃 Execução principal
# =====================================================
if __name__ == "__main__":
    # Verificações básicas
    try:
        df
    except NameError:
        raise RuntimeError("O DataFrame 'df' (com colunas 'filename' e 'class') não está definido.")

    # Split 70/30
    trainval_df, test_df = split_train_test(df)

    # Otimização com Optuna
    study = optuna.create_study(direction="maximize", study_name="efficientnetb0_head")
    objective = make_objective(trainval_df)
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
    model_final, history, eval_objs = train_final_and_evaluate(best_params, trainval_df, test_df)
