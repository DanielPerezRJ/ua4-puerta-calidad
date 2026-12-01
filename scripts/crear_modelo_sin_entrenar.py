"""Crea modelo/modelo_sin_entrenar.onnx: misma arquitectura que el modelo final
(MobileNetV2 + cabeza de 5 clases, fp16) pero con pesos aleatorios.

Sirve para demostrar que la puerta de calidad RECHAZA un modelo malo.
Necesita TensorFlow, tf2onnx y onnxconverter-common. Uso: python scripts/crear_modelo_sin_entrenar.py
"""
import os, subprocess, sys, tempfile
import onnx
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from onnxconverter_common import float16

tf.keras.utils.set_random_seed(0)
base = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None)   # sin ImageNet
entrada = layers.Input(shape=(224, 224, 3))
x = base(preprocess_input(entrada), training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
salida = layers.Dense(5, activation="softmax")(x)
modelo = models.Model(entrada, salida)

with tempfile.TemporaryDirectory() as tmp:
    sm, fp32 = os.path.join(tmp, "sm"), os.path.join(tmp, "m.onnx")
    modelo.export(sm, verbose=False)
    subprocess.run([sys.executable, "-m", "tf2onnx.convert", "--saved-model", sm,
                    "--output", fp32, "--opset", "17"], check=True, capture_output=True)
    onnx.save(float16.convert_float_to_float16(onnx.load(fp32), keep_io_types=True),
              "modelo/modelo_sin_entrenar.onnx")
print("Creado modelo/modelo_sin_entrenar.onnx")
