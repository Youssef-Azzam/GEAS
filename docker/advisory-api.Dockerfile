FROM python:3.12-slim

WORKDIR /workspace

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY docker/advisory-api-requirements.txt /tmp/advisory-api-requirements.txt
RUN pip install --no-cache-dir -r /tmp/advisory-api-requirements.txt

COPY . /workspace

EXPOSE 8088

CMD ["sh", "-c", "python -m alembic -c implementation_root/advisory_service/persistence/alembic.ini upgrade head && python -m uvicorn scripts.run_advisory_service:app --host 0.0.0.0 --port 8088"]
