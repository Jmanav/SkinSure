# ---- Build stage ----
FROM python:3.11-slim AS builder

WORKDIR /build

# System deps for opencv-python-headless (which replaces opencv-python in Docker)
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc libglib2.0-0 libgl1 && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .

# Install CPU-only PyTorch first (the index-url override), then the rest.
# Replace opencv-python with the headless variant so we skip X11/Qt deps.
RUN pip install --no-cache-dir \
        torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
        opencv-python-headless && \
    pip install --no-cache-dir . && \
    pip uninstall -y opencv-python 2>/dev/null; true

# Copy the application source so setuptools can resolve the packages.
COPY src/ src/
COPY api/ api/
RUN pip install --no-cache-dir .

# ---- Runtime stage ----
FROM python:3.11-slim AS runtime

ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA}

WORKDIR /app

# Minimal runtime libraries for OpenCV headless
RUN apt-get update && \
    apt-get install -y --no-install-recommends libglib2.0-0 libgl1 git && \
    rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code
COPY src/ src/
COPY api/ api/
COPY configs/ configs/
COPY scripts/ scripts/
COPY pyproject.toml .

# Copy model checkpoints (the .pth files are gitignored but must be present
# in the Docker build context — place them in models/checkpoints/ before building).
COPY models/checkpoints/ models/checkpoints/

# Non-root user for production
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

ENTRYPOINT ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
