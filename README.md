# Clasificador de prendas: puerta de calidad y servicio — UA4 · Clases 4 y 5

**TIEL26 · Machine Learning · Unidad 4 · Evidencia N°4** — Criterios 4.1.3 (integración continua) y
4.1.4 (implementación local / nube).

Clasificador de 5 prendas (cortavientos, gorro de lana, jockey, polera, polerón) basado en MobileNetV2
(transferencia de aprendizaje, EVA3) y exportado a ONNX fp16 (clases 1 a 3). La poda al 50 % se probó en la
clase 2, pero el presupuesto la rechazó: con los datos reales perdía 2 imágenes (85,33 %).

> **Idea:** las reglas del presupuesto de la clase 1 ya no las revisa una persona: las revisa una máquina que
> no se cansa. Cada vez que cambia el modelo, GitHub Actions ejecuta las pruebas y **bloquea** el cambio si el
> modelo no cumple.

## Qué revisa la puerta

| Prueba | Regla | Umbral (de `config/linea_base.json`) |
|---|---|---|
| `test_onnx_valido` | El archivo es un ONNX bien formado | — |
| `test_firma_entrada_salida` | Entrada `(lote, 224, 224, 3)` float32 y salida de 5 clases | — |
| `test_salida_son_probabilidades` | Las salidas son ≥ 0 y suman 1 | — |
| `test_exactitud` | Exactitud en test ≥ mínimo | perder como máximo 1 punto |
| `test_tamano_pesos` | Pesos ≤ máximo | pesar la mitad o menos |
| `test_latencia_lote_1` | Latencia con lote de 1 ≤ máximo (30 + 300, tres corridas) | no ser más lento |
| `test_control_rechaza_modelo_sin_entrenar` | Un modelo con pesos aleatorios **no** debe pasar la regla de exactitud | — |

La última prueba es un **control**: verifica que la puerta realmente distingue un modelo bueno de uno malo.

## Estructura

```
config/linea_base.json          presupuesto de la clase 1 (umbrales de la puerta)
modelo/modelo_final.onnx        modelo candidato (clase 3)
modelo/modelo_final.json        entrada esperada, clases y paridad
modelo/modelo_sin_entrenar.onnx misma arquitectura con pesos aleatorios (para probar el rechazo)
datos/test_224_fp16.npz         las 75 imágenes de test ya preprocesadas como en la EVA3
tests/                          pruebas pytest de la puerta y del servicio
servicio/                       API FastAPI + ONNX Runtime, preprocesamiento y fotos de ejemplo
Dockerfile                      contenedor del servicio (AWS, Azure o local)
PLAN_OPERACION.md               plan de operacion (clase 5)
scripts/                        cómo se generaron los datos y el modelo sin entrenar (requieren TensorFlow)
.github/workflows/              flujo de GitHub Actions
```

**¿Por qué las imágenes de test van preprocesadas?** La exactitud de la puerta debe ser exactamente la de las
clases 1 a 3. Al probar el preprocesamiento con otra librería (PIL) en vez de TensorFlow, **una de las 75
predicciones llegó a cambiar**: hay imágenes con un margen muy pequeño entre sus dos clases más probables
(la más ajustada, apenas 0,001 con el modelo final). Guardando
el tensor que produce TensorFlow (en fp16, que conserva las 75 predicciones) la puerta no necesita TensorFlow
y el resultado es idéntico. Este hallazgo es importante para la clase 5: el servicio debe preprocesar igual
que en el entrenamiento.

## Cómo se usa

**En local:**

```bash
pip install -r requirements.txt
pytest -v                                                     # evalua modelo/modelo_final.onnx
MODELO_CANDIDATO=modelo/modelo_sin_entrenar.onnx pytest -v    # debe fallar
```

En PowerShell: `$env:MODELO_CANDIDATO="modelo/modelo_sin_entrenar.onnx"; pytest -v`

**En GitHub Actions:**

- Se ejecuta solo en cada `push` que cambie el modelo, los umbrales, los datos o las pruebas.
- Para la **ejecución bloqueada**: pestaña *Actions* → *Puerta de calidad del modelo* → *Run workflow* →
  elegir `modelo/modelo_sin_entrenar.onnx`. La ejecución termina en rojo porque falla `test_exactitud`.
- Cada ejecución publica una tabla con las medidas en el resumen y guarda el reporte como artefacto.

## Resultados

Umbrales oficiales (clase 1 en Colab): exactitud ≥ 87,00 %, pesos ≤ 4,529 MB, latencia ≤ 22,31 ms.

| Candidato | Exactitud | Pesos | Latencia | Resultado |
|---|---|---|---|---|
| `modelo_final.onnx` (MobileNetV2 fp16) | 88,00 % (66/75) | 4,441 MB | 11,95 ms | ✅ APROBADO |
| `modelo_sin_entrenar.onnx` | 20,00 % (15/75) | 4,397 MB | 8,73 ms | ❌ RECHAZADO (falla exactitud) |

La latencia de esta tabla es la medida en un PC local; en Colab el mismo ONNX fp16 midió 20,97 ms, también
bajo el límite.

El modelo sin entrenar cumple tamaño y latencia (tiene la misma arquitectura), pero acierta solo el 20 %,
lo mismo que elegir al azar entre 5 clases: la puerta lo detiene.

## Clase 5: servicio y despliegue

El modelo que pasa la puerta se sirve con **FastAPI + ONNX Runtime** ([servicio/app.py](servicio/app.py)):

| Ruta | Qué hace |
|---|---|
| `POST /predecir` | Recibe una foto y responde la prenda, su probabilidad, las 5 probabilidades y si es **incierta** (margen < 0,10) |
| `GET /salud` | Chequeo de salud: ejecuta una predicción de prueba (lo usan Docker y el balanceador) |
| `GET /metricas` | Solicitudes, errores, % inciertas, latencia promedio/p95 y distribución por clase |
| `GET /info` | Modelo, variante, clases y formato de entrada |
| `GET /docs` | Página interactiva para probar subiendo fotos |

**Ejecutar en local** (desde la raíz del repositorio):

```bash
pip install -r servicio/requirements.txt
uvicorn servicio.app:app --port 8000
# abrir http://localhost:8000/docs  o:
curl -F "foto=@servicio/ejemplos/polera.jpg" localhost:8000/predecir
```

**Con Docker:** `docker build -t clasificador-prendas .` y `docker run -p 8000:8000 clasificador-prendas`

**En GitHub Actions**, después de la puerta de calidad, el job `contenedor` construye la imagen Docker, la levanta y
clasifica las 5 fotos de ejemplo. **Si el modelo no pasa la puerta, el contenedor no se construye.**

El preprocesamiento ([servicio/preprocesamiento.py](servicio/preprocesamiento.py)) replica el redimensionado de
TensorFlow con numpy. Con el modelo final, el servicio coincide con el entrenamiento en las **75 de 75**
imágenes de test. Los decodificadores JPEG de PIL y TensorFlow difieren en unos pocos niveles de color, así que
en imágenes muy dudosas el resultado podría variar (ver el plan de operación).

El plan de operación (costos, disponibilidad, monitoreo, actualización con vuelta atrás y ética del dato) está en
[PLAN_OPERACION.md](PLAN_OPERACION.md).

## Nota sobre la latencia

El umbral de latencia viene de la línea base medida en Colab, pero GitHub Actions ejecuta en otra máquina.
Por eso la regla se aplica con la misma metodología (lote 1, 30 + 300, tres corridas) y el resumen muestra
las tres corridas, para ver la variación de la CPU compartida.
