
import os

os.environ['SM_FRAMEWORK'] = 'tf.keras'

# FORÇA BACKEND NÃO-INTERATIVO (Evita erro do Qt/xcb no Linux)
import matplotlib

matplotlib.use('Agg')

import numpy as np
import tensorflow as tf
import keras
import segmentation_models as sm
import matplotlib.pyplot as plt
import random
from sklearn.model_selection import train_test_split
import cv2

# Configuração
PATCH_SIZE = 128
RANDOM_STATE = 42
PATCH_FILE = '../patches/patches_128.npz'
MODEL_FILE = 'unet_final_champion.h5'  # O modelo final treinado

# Carregar Dados
print(f"Carregando dados de: {PATCH_FILE}")
try:
    data = np.load(PATCH_FILE)
except FileNotFoundError:
    raise FileNotFoundError(f"Arquivo {PATCH_FILE} não encontrado.")

X_data = data['x']
Y_data = data['y'].astype('float32')

# Recriar divisões (igual ao treino)
X_train, X_temp, Y_train, Y_temp = train_test_split(
    X_data, Y_data, test_size=0.3, random_state=RANDOM_STATE)
X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp, Y_temp, test_size=0.5, random_state=RANDOM_STATE)

print(f"Conjunto de Teste: {len(X_test)} patches.")

# Carregar Modelo
print(f"Carregando modelo: {MODEL_FILE}")
try:
    # Carregamos sem compilar para evitar erros de loss customizada
    best_model = keras.models.load_model(MODEL_FILE, compile=False)
except OSError:
    raise OSError(f"Modelo {MODEL_FILE} não encontrado. O treino terminou?")

# Predição Inteligente (Threshold + Limpeza)
print("Gerando predições e aplicando limpeza...")

# Predição crua (Probabilidades)
Y_pred_prob = best_model.predict(X_test)

# Aplicar o MELHOR LIMIAR (Descoberto no teste anterior)
BEST_THRESHOLD = 0.8
# Usamos uint8 aqui porque o OpenCV precisa de inteiros
Y_pred_binary = (Y_pred_prob > BEST_THRESHOLD).astype(np.uint8)


# Limpeza Morfológica (Remove ruídos pequenos)
def clean_mask(mask):
    # Kernel define o tamanho da "peneira". 3x3 limpa ruídos pequenos.
    kernel = np.ones((3, 3), np.uint8)
    # Morph Open: Remove ruído branco no fundo preto
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cleaned


# Aplica a limpeza em cada imagem do lote
Y_pred_clean = []
for i in range(len(Y_pred_binary)):
    # O OpenCV espera imagem 2D, removemos canal 1
    mask_2d = Y_pred_binary[i].squeeze()
    mask_clean = clean_mask(mask_2d)
    Y_pred_clean.append(mask_clean)

Y_pred_clean = np.array(Y_pred_clean)
# Adiciona dimensão do canal de volta (N, 128, 128) -> (N, 128, 128, 1)
Y_pred_clean = np.expand_dims(Y_pred_clean, axis=-1)


# Convertemos de volta para float32 para o cálculo da métrica IoU
Y_pred_clean = Y_pred_clean.astype(np.float32)

# Recalcular IoU com a Limpeza
# Threshold 0.5 aqui serve apenas para binarizar internamente,
# pois nossos dados já são 0.0 e 1.0
metric = sm.metrics.IOUScore(threshold=0.5)
iou_clean = metric(tf.convert_to_tensor(Y_test), tf.convert_to_tensor(Y_pred_clean)).numpy()

print(f"\n>>> IoU FINAL (Com Limiar {BEST_THRESHOLD} + Limpeza): {iou_clean:.4f}")

# Visualização Comparativa
num_plots = 3
if len(X_test) < num_plots: num_plots = len(X_test)
random_indices = random.sample(range(len(X_test)), num_plots)

# Plotar 4 colunas para ver a evolução
plt.figure(figsize=(20, 5 * num_plots))
plt.suptitle(f"Evolução da Predição (IoU Final: {iou_clean:.4f})", fontsize=16)

for i, index in enumerate(random_indices):
    # Coluna 1: Original (NIR - Banda 2)
    ax = plt.subplot(num_plots, 4, i * 4 + 1)
    ax.imshow(X_test[index][:, :, 2], cmap='gray')
    ax.set_title(f"Original (NIR) - {index}")
    ax.axis('off')

    # Coluna 2: Real
    ax = plt.subplot(num_plots, 4, i * 4 + 2)
    ax.imshow(Y_test[index].squeeze(), cmap='gray')
    ax.set_title("Máscara Real")
    ax.axis('off')

    # Coluna 3: Predição (Sem Limpeza)
    ax = plt.subplot(num_plots, 4, i * 4 + 3)
    ax.imshow(Y_pred_binary[index].squeeze(), cmap='gray')
    ax.set_title(f"Predição (Limiar {BEST_THRESHOLD})")
    ax.axis('off')

    # Coluna 4: Predição (Com Limpeza)
    ax = plt.subplot(num_plots, 4, i * 4 + 4)
    ax.imshow(Y_pred_clean[index].squeeze(), cmap='gray')
    ax.set_title("Predição + Limpeza (Final)")
    ax.axis('off')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
output_filename = f"results_final_cleaned.png"
plt.savefig(output_filename)
print(f"Gráficos salvos em '{output_filename}'.")
print("--- FIM DA AVALIAÇÃO ---")