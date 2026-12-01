"""Puerta de calidad del modelo (UA4, clase 4).

Un modelo candidato solo pasa si cumple las TRES reglas del presupuesto de la clase 1:
  1. Exactitud en test >= exactitud_minima        (perder como maximo 1 punto)
  2. Tamano de los pesos <= tamano_maximo_mb      (pesar la mitad o menos)
  3. Latencia con lote de 1 <= latencia_maxima_ms (no ser mas lento)
Ademas se revisa que el archivo sea un ONNX valido y que la entrada y la salida sean las esperadas.
"""
import time

import numpy as np
import onnx
import pytest

from conftest import METRICAS, RAIZ, crear_sesion, exactitud

N_CLASES = 5


# ---------- 1. El archivo es un modelo ONNX valido con la firma esperada ----------

def test_onnx_valido(candidato):
    onnx.checker.check_model(onnx.load(str(candidato)))


def test_firma_entrada_salida(sesion):
    entrada, salida = sesion.get_inputs()[0], sesion.get_outputs()[0]
    assert entrada.type == "tensor(float)", f"La entrada debe ser float32, es {entrada.type}"
    assert list(entrada.shape[1:]) == [224, 224, 3], f"La entrada debe ser (lote, 224, 224, 3): {entrada.shape}"
    assert salida.shape[-1] == N_CLASES, f"La salida debe tener {N_CLASES} clases: {salida.shape}"


def test_salida_son_probabilidades(sesion, datos_test):
    x, _, _ = datos_test
    prob = sesion.run(None, {sesion.get_inputs()[0].name: x[:8]})[0]
    assert np.all(prob >= 0)
    np.testing.assert_allclose(prob.sum(axis=1), 1.0, atol=1e-3)


# ---------- 2. Las tres reglas del presupuesto ----------

def test_exactitud(sesion, datos_test, presupuesto):
    x, y, _ = datos_test
    acc, _ = exactitud(sesion, x, y)
    METRICAS["Exactitud"] = (f"{acc*100:.2f} % ({int(round(acc*len(y)))}/{len(y)}) | "
                             f"minimo {presupuesto['exactitud_minima']*100:.2f} %")
    assert acc >= presupuesto["exactitud_minima"] - 1e-9, (
        f"Exactitud {acc*100:.2f} % bajo el minimo {presupuesto['exactitud_minima']*100:.2f} %")


def test_tamano_pesos(candidato, presupuesto):
    # Igual que en la clase 1: solo los pesos (initializers), sin la descripcion del grafo
    mb = sum(onnx.numpy_helper.to_array(i).nbytes for i in onnx.load(str(candidato)).graph.initializer) / 1e6
    METRICAS["Tamano de pesos"] = f"{mb:.3f} MB | maximo {presupuesto['tamano_maximo_mb']:.3f} MB"
    assert mb <= presupuesto["tamano_maximo_mb"], (
        f"Pesos de {mb:.3f} MB sobre el maximo {presupuesto['tamano_maximo_mb']:.3f} MB")


def test_latencia_lote_1(sesion, datos_test, presupuesto):
    x, _, _ = datos_test
    nombre, uno = sesion.get_inputs()[0].name, x[:1]
    promedios = []
    for _ in range(3):                    # 3 corridas de 30 calentamiento + 300 mediciones
        for _ in range(30):
            sesion.run(None, {nombre: uno})
        t = []
        for _ in range(300):
            t0 = time.perf_counter()
            sesion.run(None, {nombre: uno})
            t.append((time.perf_counter() - t0) * 1000)
        promedios.append(float(np.mean(t)))
    ms = float(np.mean(promedios))
    METRICAS["Latencia (lote 1)"] = (f"{ms:.2f} ms (corridas {', '.join(f'{p:.2f}' for p in promedios)}) | "
                                     f"maximo {presupuesto['latencia_maxima_ms']:.2f} ms")
    assert ms <= presupuesto["latencia_maxima_ms"], (
        f"Latencia {ms:.2f} ms sobre el maximo {presupuesto['latencia_maxima_ms']:.2f} ms")


# ---------- 3. Control: la puerta debe rechazar un modelo sin entrenar ----------

def test_control_rechaza_modelo_sin_entrenar(datos_test, presupuesto):
    """Si un modelo con pesos aleatorios pasara la regla de exactitud, la puerta no serviria."""
    ruta = RAIZ / "modelo" / "modelo_sin_entrenar.onnx"
    if not ruta.exists():
        pytest.skip("No hay modelo_sin_entrenar.onnx")
    x, y, _ = datos_test
    acc, _ = exactitud(crear_sesion(ruta), x, y)
    assert acc < presupuesto["exactitud_minima"], (
        f"La puerta NO detecta un modelo sin entrenar (exactitud {acc*100:.2f} %)")
