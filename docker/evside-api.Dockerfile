FROM python:3.12-slim

WORKDIR /workspace

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV MALLOC_ARENA_MAX=2
ENV OMP_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV MKL_NUM_THREADS=1

COPY docker/evside-api-requirements.txt /tmp/evside-api-requirements.txt
RUN pip install --no-cache-dir -r /tmp/evside-api-requirements.txt

COPY . /workspace

EXPOSE 8090

CMD ["python", "-m", "uvicorn", "src.evside_advisory_bridge.api:app", "--host", "0.0.0.0", "--port", "8090"]
