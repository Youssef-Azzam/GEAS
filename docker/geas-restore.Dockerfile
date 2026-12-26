FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
COPY tools/requirements-restore.txt /tmp/requirements-restore.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements-restore.txt
