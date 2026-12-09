# CPU-only image for the web app. Works on Hugging Face Spaces (Docker SDK, port 7860) and Render.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860 CDD_THREADS=2
WORKDIR /srv

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

# only what inference needs: shared preprocessing, the app, the exported model
COPY src/cdd/__init__.py src/cdd/common.py src/cdd/
COPY app/ app/
COPY artifacts/meta.json artifacts/
# model.onnx (87 MB) lives on the Hugging Face Hub, not in git; fetched once at build time
ARG CDD_MODEL_REPO=TheRealDude002/crop-disease-detector-dinov2s
ARG CDD_MODEL_REV=30e8b4238ec9207730914ec4b6f7b8dc84981be4
RUN python -c "from huggingface_hub import hf_hub_download as d; d('${CDD_MODEL_REPO}','model.onnx',revision='${CDD_MODEL_REV}',local_dir='artifacts')"

RUN useradd -m appuser
USER appuser
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health')" || exit 1
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
