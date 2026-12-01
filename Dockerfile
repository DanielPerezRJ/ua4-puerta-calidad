# Servicio de clasificacion de prendas (UA4, clase 5)
# La misma imagen se puede desplegar en AWS (App Runner / ECS), Azure (Container Apps) o en un equipo local.
FROM python:3.11-slim

WORKDIR /app
COPY servicio/requirements.txt servicio/requirements.txt
RUN pip install --no-cache-dir -r servicio/requirements.txt

COPY servicio/ servicio/
COPY modelo/modelo_final.onnx modelo/modelo_final.json modelo/

# Usuario sin privilegios
RUN useradd --create-home app && chown -R app /app
USER app

ENV MODELO_PATH=/app/modelo/modelo_final.onnx \
    MARGEN_INCIERTO=0.10 \
    PYTHONUNBUFFERED=1
EXPOSE 8000

# Chequeo de salud: si falla 3 veces seguidas, la plataforma reinicia o reemplaza la replica
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/salud', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "servicio.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
