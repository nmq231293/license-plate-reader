# REST API with the trained models inside, so it also runs without internet
FROM python:3.12-slim

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY api/ api/
ARG WEIGHTS_REPO=ReynoldJN/license-plate-reader-weights
RUN WEIGHTS_REPO=$WEIGHTS_REPO python -m src.weights

# Refuse images above 50 megapixels, and do not run as root
ENV OPENCV_IO_MAX_IMAGE_PIXELS=50000000
RUN useradd --no-create-home app
USER app

EXPOSE 8000
HEALTHCHECK --start-period=20s CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://localhost:8000/health')"]
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
