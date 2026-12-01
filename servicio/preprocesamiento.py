"""Preprocesamiento de una foto para el modelo, igual que en el entrenamiento (EVA3).

En la EVA3 las imagenes se cargaron con tf.keras.utils.image_dataset_from_directory, que:
  1. decodifica la imagen a RGB (3 canales),
  2. la redimensiona a 224x224 con interpolacion bilineal SIN antialias y "half pixel centers",
  3. entrega pixeles float32 en 0-255 (el modelo normaliza por dentro).
Aqui se replica el paso 2 con numpy, para no tener que instalar TensorFlow en el servicio.
(Con el redimensionado por defecto de PIL, 1 de las 75 imagenes de test cambiaba de prediccion.)
"""
import io

import numpy as np
from PIL import Image

TAMANO = 224


def _indices(n_entrada, n_salida):
    escala = n_entrada / n_salida
    centro = (np.arange(n_salida) + 0.5) * escala - 0.5          # half pixel centers
    abajo = np.floor(centro)
    frac = (centro - abajo).astype(np.float32)
    i0 = np.clip(abajo, 0, n_entrada - 1).astype(np.int64)
    i1 = np.clip(np.ceil(centro), 0, n_entrada - 1).astype(np.int64)
    return i0, i1, frac


def redimensionar_bilineal(img, alto=TAMANO, ancho=TAMANO):
    """Equivalente a tf.image.resize(img, (alto, ancho), 'bilinear', antialias=False)."""
    img = img.astype(np.float32)
    y0, y1, fy = _indices(img.shape[0], alto)
    x0, x1, fx = _indices(img.shape[1], ancho)
    arriba = img[y0][:, x0] * (1 - fx)[None, :, None] + img[y0][:, x1] * fx[None, :, None]
    abajo = img[y1][:, x0] * (1 - fx)[None, :, None] + img[y1][:, x1] * fx[None, :, None]
    return arriba * (1 - fy)[:, None, None] + abajo * fy[:, None, None]


def preparar(contenido: bytes) -> np.ndarray:
    """Bytes de una imagen (JPEG, PNG, WebP...) -> tensor (1, 224, 224, 3) float32 en 0-255."""
    with Image.open(io.BytesIO(contenido)) as im:
        im.seek(0)                                   # primer cuadro si es animada
        rgb = np.asarray(im.convert("RGB"))
    return redimensionar_bilineal(rgb)[None, ...]
