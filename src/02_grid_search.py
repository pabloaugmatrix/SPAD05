import numpy as np
from sklearn.model_selection import train_test_split
import os
import gc  # Garbage Collector para limpar memória RAM
from sklearn.utils import shuffle

# Configuração do Ambiente e Mixed Precision
os.environ['SM_FRAMEWORK'] = 'tf.keras'
import segmentation_models as sm
import tensorflow as tf

keras = tf.keras
from tensorflow.keras import mixed_precision

# ATIVA PRECISÃO MISTA (Salva muita memória VRAM)
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)
print('Mixed precision enabled')

# Configurações Globais
PATCH_FILE = '../patches/patches_128.npz'
BATCH_SIZE = 2
EPOCHS = 15
RANDOM_STATE = 42

# Definição da Grade de Experimentos
BACKBONES = ['mobilenetv2', 'resnet34', 'efficientnetb0']
OPTIMIZERS = ['Adam', 'AdamW']

# Carregamento de Dados
print(f"--- Carregando dados de: {PATCH_FILE} ---")
try:
    data = np.load(PATCH_FILE)
except FileNotFoundError:
    raise FileNotFoundError(
        f"ERRO: Arquivo {PATCH_FILE} não encontrado! Gere os patches 128x128 no script 01 primeiro.")

X_data = data['x']
Y_data = data['y'].astype('float32')

# Divisão dos dados
X_train, X_temp, Y_train, Y_temp = train_test_split(
    X_data, Y_data, test_size=0.3, random_state=RANDOM_STATE)
X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp, Y_temp, test_size=0.5, random_state=RANDOM_STATE)


# Data Augmentation
def augment_data(images, masks):
    """
    Gera as 8 variações geométricas possíveis (Grupo D4).
    Aumenta o dataset em 8x.
    """
    aug_images = []
    aug_masks = []

    print("Iniciando Data Augmentation (Geométrico)...")

    for x, y in zip(images, masks):
        # 1. Original
        aug_images.append(x)
        aug_masks.append(y)
        # 2. Rotação 90
        aug_images.append(np.rot90(x, k=1))
        aug_masks.append(np.rot90(y, k=1))
        # 3. Rotação 180
        aug_images.append(np.rot90(x, k=2))
        aug_masks.append(np.rot90(y, k=2))
        # 4. Rotação 270
        aug_images.append(np.rot90(x, k=3))
        aug_masks.append(np.rot90(y, k=3))

        # Flips base
        x_flip = np.flipud(x)
        y_flip = np.flipud(y)

        # 5. Flip Vertical
        aug_images.append(x_flip)
        aug_masks.append(y_flip)
        # 6. Flip + Rot 90
        aug_images.append(np.rot90(x_flip, k=1))
        aug_masks.append(np.rot90(y_flip, k=1))
        # 7. Flip + Rot 180
        aug_images.append(np.rot90(x_flip, k=2))
        aug_masks.append(np.rot90(y_flip, k=2))
        # 8. Flip + Rot 270
        aug_images.append(np.rot90(x_flip, k=3))
        aug_masks.append(np.rot90(y_flip, k=3))

    return np.array(aug_images), np.array(aug_masks)


print("Aplicando Data Augmentation...")
X_train_aug, Y_train_aug = augment_data(X_train, Y_train)

# EMBARALHAMENTO
X_train_aug, Y_train_aug = shuffle(X_train_aug, Y_train_aug, random_state=RANDOM_STATE)

print(f"Patches de Treino (Total): {len(X_train_aug)}")
print(f"Patches de Validação: {len(X_val)}")

# Loop de Experimentos

results_summary = []

print("\n========================================")
print(" INICIANDO GRID SEARCH (6 Experimentos)")
print("========================================\n")

for backbone in BACKBONES:
    for opt_name in OPTIMIZERS:

        experiment_name = f"unet_{backbone}_{opt_name}"
        filename = f"{experiment_name}.h5"

        print(f"\n>>> Rodando Experimento: {experiment_name}")

        # Definir o Otimizador
        if opt_name == 'Adam':
            optimizer = keras.optimizers.Adam(learning_rate=0.001)
        elif opt_name == 'AdamW':
            optimizer = keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.004)

        # Construir o Modelo
        input_shape = (X_train.shape[1], X_train.shape[2], X_train.shape[3])

        model = sm.Unet(backbone,
                        encoder_weights=None,
                        input_shape=input_shape,
                        classes=1,
                        activation='sigmoid')

        loss = sm.losses.DiceLoss()
        metric = sm.metrics.IOUScore(threshold=0.5)

        # loss scaling é automático com policy mixed_float16 no keras moderno
        model.compile(optimizer=optimizer, loss=loss, metrics=[metric])

        # Treinar
        try:
            history = model.fit(
                X_train_aug, Y_train_aug,
                validation_data=(X_val, Y_val),
                batch_size=BATCH_SIZE,
                epochs=EPOCHS,
                shuffle=True,
                verbose=1,
                callbacks=[
                    keras.callbacks.ModelCheckpoint(filename,
                                                    save_best_only=True,
                                                    monitor='val_iou_score',
                                                    mode='max'),
                    keras.callbacks.EarlyStopping(monitor='val_iou_score',
                                                  patience=4,
                                                  mode='max')
                ]
            )

            best_val_iou = max(history.history['val_iou_score'])
            print(f"✅ Sucesso! Melhor IoU Validação: {best_val_iou:.4f}")

            results_summary.append({
                'experimento': experiment_name,
                'melhor_val_iou': best_val_iou,
                'arquivo': filename
            })

        except Exception as e:
            print(f"❌ Erro no experimento {experiment_name}: {e}")
            results_summary.append({
                'experimento': experiment_name,
                'melhor_val_iou': 0.0,
                'arquivo': 'ERRO'
            })

        # LIMPEZA DE MEMÓRIA
        print("Limpando memória da GPU...")

        # Deleta apenas se existir no escopo local
        if 'model' in locals(): del model
        if 'history' in locals(): del history
        if 'optimizer' in locals(): del optimizer

        keras.backend.clear_session()
        gc.collect()
        print("----------------------------------------")

# Relatório Final

print("\n\n========================================")
print(" RESUMO FINAL DOS RESULTADOS")
print("========================================")
print(f"{'EXPERIMENTO':<30} | {'IOU (Val)':<10} | {'ARQUIVO'}")
print("-" * 60)

results_summary.sort(key=lambda x: x['melhor_val_iou'], reverse=True)

for res in results_summary:
    print(f"{res['experimento']:<30} | {res['melhor_val_iou']:.4f}     | {res['arquivo']}")

print("========================================")