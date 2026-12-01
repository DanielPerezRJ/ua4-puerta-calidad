"""Configuracion comun de la puerta de calidad.

El modelo candidato se elige con la variable de entorno MODELO_CANDIDATO
(por defecto modelo/modelo_final.onnx). Los umbrales salen de config/linea_base.json,
es decir, del presupuesto definido en la clase 1.
"""
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

RAIZ = Path(__file__).resolve().parents[1]
METRICAS = {}


def ruta_candidato():
    return RAIZ / os.environ.get("MODELO_CANDIDATO", "modelo/modelo_final.onnx")


def crear_sesion(ruta):
    opciones = ort.SessionOptions()
    opciones.intra_op_num_threads = os.cpu_count() or 1
    return ort.InferenceSession(str(ruta), opciones, providers=["CPUExecutionProvider"])


def exactitud(sesion, x, y, lote=25):
    nombre = sesion.get_inputs()[0].name
    prob = np.concatenate([sesion.run(None, {nombre: x[i:i + lote]})[0] for i in range(0, len(x), lote)])
    return float((prob.argmax(axis=1) == y).mean()), prob


@pytest.fixture(scope="session")
def presupuesto():
    with open(RAIZ / "config" / "linea_base.json", encoding="utf-8") as f:
        return json.load(f)["presupuesto"]


@pytest.fixture(scope="session")
def datos_test():
    d = np.load(RAIZ / "datos" / "test_224_fp16.npz")
    return d["x"].astype(np.float32), d["y"], [str(c) for c in d["clases"]]


@pytest.fixture(scope="session")
def candidato():
    ruta = ruta_candidato()
    assert ruta.exists(), f"No existe el modelo candidato: {ruta}"
    METRICAS["Modelo"] = str(ruta.relative_to(RAIZ)).replace("\\", "/")
    return ruta


@pytest.fixture(scope="session")
def sesion(candidato):
    return crear_sesion(candidato)


def pytest_sessionfinish(session, exitstatus):
    """Escribe un resumen legible (y lo publica en GitHub Actions si corresponde)."""
    if not METRICAS:
        return
    estado = "APROBADO" if exitstatus == 0 else "RECHAZADO"
    filas = "\n".join(f"| {k} | {v} |" for k, v in METRICAS.items())
    texto = f"## Puerta de calidad: {estado}\n\n| Medida | Valor |\n|---|---|\n{filas}\n"
    (RAIZ / "reporte_puerta.md").write_text(texto, encoding="utf-8")
    resumen = os.environ.get("GITHUB_STEP_SUMMARY")
    if resumen:
        with open(resumen, "a", encoding="utf-8") as f:
            f.write(texto)
