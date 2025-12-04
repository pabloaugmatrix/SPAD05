import os

os.environ['SM_FRAMEWORK'] = 'tf.keras'

import numpy as np
import rasterio
import tensorflow as tf
import keras
import cv2
from tqdm import tqdm

# --- CONFIGURAÇÃO ---

# 1. Defina seus arquivos de entrada (Use os ALINHADOS do passo 0)
# A ordem DEVE SER A MESMA usada no empilhamento do script 01 (ex: R, G, NIR, RE)
BAND_FILES = [
    '../imagens/viagem_2-20251029T233127Z-1-001/viagem_2/realinhadas/green_aligned.tif',
    '../imagens/viagem_2-20251029T233127Z-1-001/viagem_2/realinhadas/nir_aligned.tif',
    '../imagens/viagem_2-20251029T233127Z-1-001/viagem_2/realinhadas/red_aligned.tif',
    '../imagens/viagem_2-20251029T233127Z-1-001/viagem_2/realinhadas/rededge_aligned.tif'
]

OUTPUT_MAP_PATH = 'mapa_estresse_final_completo.tif'
MODEL_FILE = 'unet_final_champion.h5'

PATCH_SIZE = 128
THRESHOLD = 0.8  # O limiar vencedor


# calcular o Máximo Global
def get_global_max(file_list):
    print("--- Etapa 1: Calculando o valor Máximo Global ---")
    global_max = 0
    for f in file_list:
        with rasterio.open(f) as src:
            for block_index, window in src.block_windows(1):
                data = src.read(1, window=window)
                if data.size > 0:
                    current_max = data.max()
                    if current_max > global_max:
                        global_max = current_max
    print(f"✅ Valor Máximo Global encontrado: {global_max}")
    return float(global_max)


MAX_VAL = get_global_max(BAND_FILES)

# Carregar o Modelo
print(f"\n--- Etapa 2: Carregando Modelo {MODEL_FILE} ---")
model = keras.models.load_model(MODEL_FILE, compile=False)


# Função de Predição
def predict_patch(patch_stack):
    # Adiciona batch e Normaliza
    patch_batch = np.expand_dims(patch_stack, axis=0)
    patch_norm = patch_batch.astype('float32') / MAX_VAL

    # Predição
    prob_map = model.predict(patch_norm, verbose=0)

    # Threshold e Limpeza
    binary_map = (prob_map > THRESHOLD).astype(np.uint8).squeeze()
    kernel = np.ones((3, 3), np.uint8)
    clean_map = cv2.morphologyEx(binary_map, cv2.MORPH_OPEN, kernel)

    return clean_map


# Processamento Principal
print("\n--- Etapa 3: Gerando o Mapa Final ---")

with rasterio.open(BAND_FILES[0]) as src_template:
    meta = src_template.meta.copy()
    height = src_template.height
    width = src_template.width

    meta.update({
        'count': 1,
        'dtype': 'uint8',
        'driver': 'GTiff',
        'compress': 'lzw',
        'nodata': 0
    })

    print(f"Dimensões da imagem: {width}x{height}")

    src_files = [rasterio.open(f) for f in BAND_FILES]

    try:
        with rasterio.open(OUTPUT_MAP_PATH, 'w', **meta) as dst:

            for y in tqdm(range(0, height, PATCH_SIZE), desc="Processando"):
                for x in range(0, width, PATCH_SIZE):

                    # Janela de LEITURA (Pode sair para fora, o rasterio corta)
                    read_window = rasterio.windows.Window(x, y, PATCH_SIZE, PATCH_SIZE)

                    bands_data = []
                    real_h, real_w = 0, 0

                    for src in src_files:
                        # Rasterio automaticamente trunca a leitura nas bordas
                        b = src.read(1, window=read_window)
                        real_h, real_w = b.shape  # Pega o tamanho REAL lido (ex: 39x128 na borda)
                        bands_data.append(b)

                    stack = np.dstack(bands_data)

                    # Padding (se for menor que 128)
                    pad_h = PATCH_SIZE - real_h
                    pad_w = PATCH_SIZE - real_w

                    if pad_h > 0 or pad_w > 0:
                        stack = np.pad(stack, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant')

                    # Predição
                    prediction = predict_patch(stack)

                    # Remove padding (volta para o tamanho real)
                    if pad_h > 0 or pad_w > 0:
                        prediction = prediction[:real_h, :real_w]

                    # Criamos uma janela de ESCRITA que respeita o tamanho real (sem estourar a borda)
                    write_window = rasterio.windows.Window(x, y, real_w, real_h)

                    dst.write(prediction, 1, window=write_window)

    finally:
        for src in src_files:
            src.close()

print(f"\n✅ CONCLUÍDO! Mapa salvo em: {os.path.abspath(OUTPUT_MAP_PATH)}")