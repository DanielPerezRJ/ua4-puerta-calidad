"""Servicio de clasificacion de prendas (UA4, clase 5).

FastAPI + ONNX Runtime: recibe una foto y responde la prenda con su probabilidad.
Ejecutar desde la raiz del repositorio:
    uvicorn servicio.app:app --host 0.0.0.0 --port 8000
Documentacion interactiva (para probar subiendo fotos): http://localhost:8000/docs

Variables de entorno:
    MODELO_PATH      ruta del .onnx (por defecto modelo/modelo_final.onnx). Cambiarla = actualizar o volver atras.
    MARGEN_INCIERTO  diferencia minima entre las dos clases mas probables para considerar segura la respuesta (0.10).
"""
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import UnidentifiedImageError

from servicio.preprocesamiento import preparar

RAIZ = Path(__file__).resolve().parents[1]
MODELO_PATH = Path(os.environ.get("MODELO_PATH", RAIZ / "modelo" / "modelo_final.onnx"))
MARGEN_INCIERTO = float(os.environ.get("MARGEN_INCIERTO", "0.10"))
TAMANO_MAX_BYTES = 10 * 1024 * 1024

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("servicio")

# ---------- Carga del modelo (una sola vez, al iniciar) ----------
_info_path = MODELO_PATH.with_suffix(".json")
INFO = json.loads(_info_path.read_text(encoding="utf-8")) if _info_path.exists() else {}
CLASES = INFO.get("clases", ["cortavientos", "gorro_lana", "jockey", "polera", "poleron"])

_opciones = ort.SessionOptions()
_opciones.intra_op_num_threads = os.cpu_count() or 1
SESION = ort.InferenceSession(str(MODELO_PATH), _opciones, providers=["CPUExecutionProvider"])
ENTRADA = SESION.get_inputs()[0].name
INICIO = time.time()

# ---------- Metricas en memoria (para el monitoreo) ----------
METRICAS = {"solicitudes": 0, "errores": 0, "inciertas": 0, "latencias_ms": [], "por_clase": Counter()}

app = FastAPI(title="Clasificador de prendas", version=INFO.get("variante_clase2", "1.0"),
              description="MobileNetV2 (transferencia de aprendizaje) en ONNX fp16 (TIEL26 · UA4)")


@app.get("/salud")
def salud():
    """Chequeo de salud: lo usa el balanceador / Docker para saber si la replica puede recibir trafico."""
    prueba = SESION.run(None, {ENTRADA: np.zeros((1, 224, 224, 3), np.float32)})[0]
    return {"estado": "ok", "modelo": MODELO_PATH.name, "salida_valida": bool(prueba.shape == (1, len(CLASES))),
            "segundos_activo": round(time.time() - INICIO, 1)}


@app.get("/info")
def info():
    return {"modelo": MODELO_PATH.name, "variante": INFO.get("variante_clase2"), "origen": INFO.get("origen"),
            "clases": CLASES, "entrada": INFO.get("entrada"), "margen_incierto": MARGEN_INCIERTO,
            "onnxruntime": ort.__version__}


@app.post("/predecir")
async def predecir(foto: UploadFile = File(..., description="Foto de una prenda (JPEG, PNG o WebP)")):
    contenido = await foto.read()
    if not contenido or len(contenido) > TAMANO_MAX_BYTES:
        METRICAS["errores"] += 1
        raise HTTPException(status_code=400, detail="Archivo vacio o mayor a 10 MB")
    try:
        x = preparar(contenido)
    except (UnidentifiedImageError, OSError, ValueError):
        METRICAS["errores"] += 1
        raise HTTPException(status_code=400, detail="El archivo no es una imagen valida")

    t0 = time.perf_counter()
    prob = SESION.run(None, {ENTRADA: x})[0][0]
    ms = (time.perf_counter() - t0) * 1000

    orden = np.argsort(prob)[::-1]
    margen = float(prob[orden[0]] - prob[orden[1]])
    clase = CLASES[int(orden[0])]
    incierta = margen < MARGEN_INCIERTO

    METRICAS["solicitudes"] += 1
    METRICAS["inciertas"] += int(incierta)
    METRICAS["por_clase"][clase] += 1
    METRICAS["latencias_ms"] = (METRICAS["latencias_ms"] + [ms])[-1000:]
    # Registro estructurado: solo el resultado, nunca la imagen (etica del dato)
    log.info(json.dumps({"evento": "prediccion", "clase": clase, "prob": round(float(prob[orden[0]]), 4),
                         "margen": round(margen, 4), "incierta": incierta, "latencia_ms": round(ms, 2)}))

    return {"prenda": clase, "probabilidad": round(float(prob[orden[0]]), 4), "incierta": incierta,
            "margen": round(margen, 4), "latencia_ms": round(ms, 2),
            "probabilidades": {c: round(float(p), 4) for c, p in zip(CLASES, prob)}}


@app.get("/metricas")
def metricas():
    """Resumen para monitoreo: volumen, errores, latencia y distribucion de clases (detecta cambios en los datos)."""
    lat = METRICAS["latencias_ms"]
    n = METRICAS["solicitudes"]
    return {"solicitudes": n, "errores": METRICAS["errores"],
            "porcentaje_inciertas": round(100 * METRICAS["inciertas"] / n, 1) if n else 0.0,
            "latencia_ms": {"promedio": round(float(np.mean(lat)), 2) if lat else None,
                            "p95": round(float(np.percentile(lat, 95)), 2) if lat else None},
            "por_clase": dict(METRICAS["por_clase"])}
