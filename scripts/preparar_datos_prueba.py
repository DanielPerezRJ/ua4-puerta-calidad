"""Genera datos/test_224_fp16.npz con el MISMO preprocesamiento de la EVA3 y la clase 1.

Se ejecuta una sola vez (necesita TensorFlow). Asi la puerta de calidad en GitHub Actions
no necesita TensorFlow: solo numpy + onnxruntime.

Uso:  python scripts/preparar_datos_prueba.py <carpeta_test> datos/test_224_fp16.npz
"""
import sys
import numpy as np
import tensorflow as tf

carpeta, salida = sys.argv[1], sys.argv[2]
ds = tf.keras.utils.image_dataset_from_directory(
    carpeta, image_size=(224, 224), batch_size=32, shuffle=False)   # igual que en la EVA3
x = np.concatenate([a.numpy() for a, _ in ds]).astype(np.float16)    # fp16: conserva las 75 predicciones
y = np.concatenate([b.numpy() for _, b in ds]).astype(np.int64)
np.savez_compressed(salida, x=x, y=y, clases=np.array(ds.class_names))
print(f"{len(y)} imagenes -> {salida}  clases={ds.class_names}")
