ARG PYTORCH_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
FROM ${PYTORCH_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    SGSRAN_CACHE_DIR=/cache/decoder_lookup_tables \
    SGSRAN_CHECKPOINT_ROOT=/checkpoints \
    SGSRAN_MAX_UPLOAD_BYTES=134217728 \
    SGSRAN_MAX_OUTPUT_BYTES=8589934592 \
    SGSRAN_MAX_PLANE_PIXELS=16777216 \
    SGSRAN_MAX_PREVIEW_SLICES=64 \
    SGSRAN_PREVIEW_TILE_EDGE=192

WORKDIR /app

COPY requirements-runtime.txt ./
RUN python -m pip install --no-cache-dir -r requirements-runtime.txt

COPY . ./

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin sgsran \
    && mkdir -p /cache/decoder_lookup_tables /checkpoints /data /output \
        /tmp/matplotlib /tmp/numba_cache \
    && chown -R sgsran:sgsran /app /cache /output /tmp/matplotlib /tmp/numba_cache

USER sgsran

EXPOSE 8000
VOLUME ["/cache", "/checkpoints", "/data", "/output"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)" || exit 1

ENTRYPOINT ["python", "-m", "sgsran_service"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]

