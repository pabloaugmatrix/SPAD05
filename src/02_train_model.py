import numpy as np
from sklearn.model_selection import train_test_split
import os

os.environ['SM_FRAMEWORK'] = 'tf.keras'

import segmentation_models as sm
import tensorflow as tf
from tensorflow.keras import mixed_precision

keras = tf.keras


# redução do uso de VRAM pela metade, permitindo o ResNet34 rodar liso
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)
print('Mixed precision enabled')

# Configurações
PATCH_FILE = '../patches/patches_128.npz'
BATCH_SIZE = 2
EPOCHS = 100

# Carregamento
print("Carregando dados...")
data = np.load(PATCH_FILE)
X_data = data['x']
Y_data = data['y'].astype('float32')

print(f"Dados originais carregados: {len(X_data)}")

# Divisão (Split)
X_train, X_temp, Y_train, Y_temp = train_test_split(
    X_data, Y_data, test_size=0.3, random_state=42)

X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp, Y_temp, test_size=0.5, random_state=42)


# Função de Data Augmentation
def augment_data(images, masks):
    aug_images = []
    aug_masks = []

    print("Iniciando Data Augmentation (8x Geométrico Completo)...")

    for x, y in zip(images, masks):
        # 1. Original
        aug_images.append(x)
        aug_masks.append(y)
        # 2. Rot 90
        aug_images.append(np.rot90(x, k=1))
        aug_masks.append(np.rot90(y, k=1))
        # 3. Rot 180
        aug_images.append(np.rot90(x, k=2))
        aug_masks.append(np.rot90(y, k=2))
        # 4. Rot 270
        aug_images.append(np.rot90(x, k=3))
        aug_masks.append(np.rot90(y, k=3))

        # Flips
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


# Aplica o augmentation
print(f"Tamanho do Treino ANTES: {len(X_train)}")
X_train_aug, Y_train_aug = augment_data(X_train, Y_train)
print(f"Tamanho do Treino DEPOIS: {len(X_train_aug)}")

# Definição do Modelo (CAMPEÃO: ResNet34)
loss = sm.losses.DiceLoss()
metric = sm.metrics.IOUScore(threshold=0.5)

input_h, input_w, input_c = X_train.shape[1:]

model = sm.Unet('resnet34',
                encoder_weights=None,
                input_shape=(input_h, input_w, input_c),
                classes=1,
                activation='sigmoid')

# Otimizador CAMPEÃO: Adam
optimizer = keras.optimizers.Adam(learning_rate=0.001)

model.compile(optimizer=optimizer, loss=loss, metrics=[metric])

# Treinamento
print("Iniciando treinamento do CAMPEÃO...")

# Nome final do arquivo
model_filename = 'unet_final_champion.h5'

history = model.fit(
    X_train_aug, Y_train_aug,
    validation_data=(X_val, Y_val),
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    shuffle=True,
    callbacks=[
        keras.callbacks.ModelCheckpoint(model_filename,
                                        save_best_only=True,
                                        monitor='val_iou_score',
                                        mode='max'),
        keras.callbacks.EarlyStopping(monitor='val_iou_score',
                                      patience=15,
                                      mode='max')
    ]
)

print(f"Treinamento concluído. Modelo final salvo em: {model_filename}")