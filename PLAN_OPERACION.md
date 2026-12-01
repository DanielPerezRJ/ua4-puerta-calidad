# Plan de operación — Clasificador de prendas

**TIEL26 · UA4 · Clase 5 · Criterio 4.1.4** — Modelo: MobileNetV2 (transferencia de aprendizaje) en ONNX fp16

## 1. Qué se pone en producción

Un servicio HTTP (FastAPI + ONNX Runtime) que recibe la foto de una prenda y responde la categoría
(cortavientos, gorro de lana, jockey, polera o polerón), su probabilidad y una marca de **incierta** cuando la
diferencia entre las dos clases más probables es menor a 0,10.

| Medida (Colab, CPU) | Línea base EVA3 (Keras fp32) | Modelo en producción (ONNX fp16) |
|---|---|---|
| Exactitud en test | 88,00 % (66/75) | 88,00 % (66/75) |
| Tamaño de pesos | 9,06 MB | 4,44 MB |
| Latencia del modelo (lote 1) | 22,31 ms | 20,97 ms (≈ 12 ms en un PC local) |

La poda al 50 % se evaluó en la clase 2 y se descartó: con los datos reales bajó a 85,33 % (perdía 2 imágenes).

Uso previsto (EVA3): etiquetar automáticamente fotos del catálogo de una tienda de ropa en línea.

## 2. ¿Edge o nube?

**Decisión: nube, con un contenedor Docker.**

- **Costo:** el modelo es liviano (4,4 MB, 12 a 21 ms por foto en CPU), así que no necesita GPU. Un contenedor pequeño
  (0,5 vCPU, 1 GB) basta, y en plataformas que cobran por uso el costo es casi cero cuando no hay tráfico.
- **Alta disponibilidad:** en la nube se pueden mantener 2 réplicas en zonas distintas detrás de un balanceador.
  En un solo equipo local (edge), si el equipo se apaga, el servicio se cae.
- **Actualización:** con un solo servicio central, cambiar el modelo es cambiar una imagen. En edge habría que
  actualizar cada dispositivo.
- **Cuándo convendría edge:** una app móvil que deba funcionar sin internet. Es viable porque el modelo pesa
  4,4 MB, pero no es el caso de uso del catálogo.

**Enfoque multicloud:** la misma imagen Docker (construida y probada por GitHub Actions) se puede desplegar sin
cambios en **AWS App Runner o ECS Fargate**, en **Azure Container Apps** o en un servidor propio. Así no se depende
de un solo proveedor y se puede migrar si cambian los precios.

## 3. Costos (estimación referencial)

Supuesto: 2 réplicas de 0,5 vCPU y 1 GB, y un volumen bajo (miles de fotos al día).

| Opción | Cómo cobra | Estimación mensual |
|---|---|---|
| Azure Container Apps | Por segundo de uso, con una cuota mensual gratuita | Probablemente dentro de la cuota gratuita o pocos USD |
| AWS App Runner | Por vCPU/GB por hora activa, más la memoria reservada en reposo | Del orden de 10 a 30 USD con 2 réplicas |
| Servidor local | Equipo + energía + mantención | Sin costo de nube, pero sin alta disponibilidad |

*Los precios cambian: antes de desplegar se deben confirmar en las calculadoras oficiales de cada proveedor.*
Como cada foto toma unos 12 a 21 ms en el modelo, una réplica atiende decenas de fotos por segundo, así que para este volumen
no hace falta escalar.

## 4. Disponibilidad

- **Mínimo 2 réplicas**, en zonas distintas, detrás del balanceador de la plataforma.
- **Chequeo de salud:** `GET /salud` ejecuta una predicción de prueba. Docker y la plataforma lo consultan cada
  30 s; si falla 3 veces seguidas, la réplica se reemplaza sola.
- **Autoescalado:** se agregan réplicas si la CPU supera el 70 % o la latencia p95 supera el presupuesto.
- **Límites de entrada:** máximo 10 MB por foto; los archivos que no son imágenes se rechazan con error 400.

## 5. Monitoreo

| Qué se mide | Dónde | Alerta |
|---|---|---|
| Latencia promedio y p95 | `/metricas` y registros | p95 sobre el presupuesto de latencia |
| Errores (400/500) | `/metricas` y registros | más de 5 % de las solicitudes |
| % de predicciones inciertas | `/metricas` | sube sobre ~15 %: llegan fotos distintas a las del entrenamiento |
| Distribución por clase | `/metricas` | cambia bruscamente (por ejemplo, todo sale "polerón") |
| Exactitud real | Revisión humana mensual de una muestra etiquetada | cae más de 1 punto bajo la línea base |

Cada predicción se registra como una línea JSON con la clase, la probabilidad, el margen y la latencia.
**Nunca se guarda la imagen.**

## 6. Actualización con vuelta atrás

1. El modelo nuevo se sube al repositorio con un *pull request*.
2. **GitHub Actions ejecuta la puerta de calidad:** si no cumple exactitud, tamaño y latencia, el cambio se bloquea
   y no se construye el contenedor. Esto ya se demostró con el modelo sin entrenar.
3. Si pasa, se construye una imagen etiquetada con la versión (por ejemplo `clasificador:<commit>`).
4. **Despliegue gradual:** la nueva versión recibe primero ~10 % del tráfico y se comparan sus métricas con las de
   la versión anterior.
5. **Vuelta atrás:** si empeora, se redirige el 100 % del tráfico a la imagen anterior, que sigue guardada.
   Es un solo cambio de etiqueta y no requiere reentrenar. En un servidor local basta con apuntar `MODELO_PATH`
   al `.onnx` anterior.

## 7. Ética del dato

- **Privacidad:** las fotos se procesan en memoria y no se almacenan. Los registros solo contienen el resultado.
  En la EVA3 ya se retiró del dataset una imagen con el rostro de una persona.
- **Origen de los datos:** el dataset se armó con imágenes de buscadores web con fines educativos. Para un uso
  comercial real habría que reemplazarlo por fotos propias o con licencia.
- **Sesgos:** predominan las fotos tipo catálogo (fondo blanco). El modelo puede fallar más con fotos caseras,
  con poca luz o con estilos poco representados. Se vigila con el % de inciertas y la revisión mensual.
- **Decisión humana:** una predicción marcada como *incierta* no se etiqueta automáticamente: pasa a revisión
  de una persona.

## 8. Riesgos conocidos

- **Diferencia entre entrenamiento y servicio:** el servicio decodifica las fotos con PIL y el entrenamiento usó
  TensorFlow. El redimensionado se replicó exactamente, pero los decodificadores JPEG difieren en unos pocos
  niveles de color. Con el modelo final las **75 de 75** predicciones del test coinciden, pero en una prueba
  con otra variante cambió una imagen dudosa. El modelo final tiene 2 imágenes de test con margen menor a 0,10
  (la más ajustada, 0,001): justo el tipo de caso que la marca *incierta* envía a revisión.
- **Test pequeño:** con 75 imágenes, cada imagen vale 1,33 puntos, así que la exactitud tiene un margen de error
  grande. Se necesitan más datos reales para confirmarla.
- **Confusiones conocidas:** cortavientos con polerón, y jockey fotografiado sin visera.
