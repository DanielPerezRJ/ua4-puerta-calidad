"""Pruebas del servicio (clase 5): que responda, que clasifique bien los ejemplos y que rechace basura."""
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from servicio.app import CLASES, app  # noqa: E402

cliente = TestClient(app)
EJEMPLOS = sorted((RAIZ / "servicio" / "ejemplos").glob("*.jpg"))


def test_salud():
    r = cliente.get("/salud")
    assert r.status_code == 200
    assert r.json()["estado"] == "ok" and r.json()["salida_valida"]


@pytest.mark.parametrize("foto", EJEMPLOS, ids=lambda p: p.stem)
def test_predice_ejemplos(foto):
    r = cliente.post("/predecir", files={"foto": (foto.name, foto.read_bytes(), "image/jpeg")})
    assert r.status_code == 200
    datos = r.json()
    assert datos["prenda"] in CLASES
    assert abs(sum(datos["probabilidades"].values()) - 1) < 1e-2
    assert datos["prenda"] == foto.stem, f"{foto.name}: predijo {datos['prenda']}"


def test_rechaza_archivo_que_no_es_imagen():
    r = cliente.post("/predecir", files={"foto": ("nota.txt", b"esto no es una imagen", "text/plain")})
    assert r.status_code == 400


def test_metricas_registran_solicitudes():
    r = cliente.get("/metricas")
    assert r.status_code == 200 and r.json()["solicitudes"] >= len(EJEMPLOS)
