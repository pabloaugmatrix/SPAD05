import os

os.environ['SM_FRAMEWORK'] = 'tf.keras'
import numpy as np
import tensorflow as tf
import keras
import segmentation_models as sm
from sklearn.model_selection import train_test_split

#CONFIGURAÇÃO
PATCH_FILE = '../patches/patches_128.npz'
MODEL_FILE = 'unet_final_champion.h5'
RANDOM_STATE = 42

# Carregar Dados
print("Carregando dados...")
data = np.load(PATCH_FILE)
X_data = data['x']
Y_data = data['y'].astype('float32')

# Recriar divisões (igual ao treino)
X_train, X_temp, Y_train, Y_temp = train_test_split(
    X_data, Y_data, test_size=0.3, random_state=RANDOM_STATE)
X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp, Y_temp, test_size=0.5, random_state=RANDOM_STATE)

# Carregar Modelo
print(f"Carregando {MODEL_FILE}...")
model = keras.models.load_model(MODEL_FILE, compile=False)

# Fazer Predições Cruas (Probabilidades)
print("Gerando predições (probabilidades)...")
# Aqui pegamos os valores float (0.0 a 1.0) SEM arredondar ainda
Y_pred_prob = model.predict(X_test)

# Testar Limiares
print("\n--- TESTE DE LIMIARES (THRESHOLD) ---")
print(f"{'Limiar':<10} | {'IoU Score':<10}")
print("-" * 25)

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
best_iou = 0
best_thresh = 0

for t in thresholds:
    # Aplica o limiar: tudo > t vira 1, resto vira 0
    Y_pred_binary = (Y_pred_prob > t).astype(np.float32)

    # Calcula IoU usando a função do framework
    # Precisamos instanciar a métrica para cada teste ou resetar estados
    metric = sm.metrics.IOUScore(threshold=t)

    # O Keras metrics espera tensores
    iou = metric(tf.convert_to_tensor(Y_test), tf.convert_to_tensor(Y_pred_binary)).numpy()

    print(f"{t:<10} | {iou:.4f}")

    if iou > best_iou:
        best_iou = iou
        best_thresh = t

print("-" * 25)
print(f"🏆 MELHOR RESULTADO: Limiar {best_thresh} com IoU {best_iou:.4f}")