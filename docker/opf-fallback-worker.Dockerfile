FROM python:3.12-slim

WORKDIR /workspace

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY docker/opf-fallback-worker-requirements.txt /tmp/opf-fallback-worker-requirements.txt
RUN pip install --no-cache-dir -r /tmp/opf-fallback-worker-requirements.txt

COPY docker/opf-fallback-worker-extra-requirements.txt /tmp/opf-fallback-worker-extra-requirements.txt
RUN pip install --no-cache-dir -r /tmp/opf-fallback-worker-extra-requirements.txt

COPY . /workspace

CMD ["python", "scripts/run_opf_fallback_worker.py"]
