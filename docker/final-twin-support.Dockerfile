FROM python:3.12-slim

WORKDIR /workspace

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY docker/final-twin-support-requirements.txt /tmp/final-twin-support-requirements.txt
RUN pip install --no-cache-dir -r /tmp/final-twin-support-requirements.txt

COPY . /workspace

EXPOSE 5178

CMD ["python", "scripts/serve_pf_surrogate_dashboard.py", "--host", "0.0.0.0", "--port", "5178", "--static-root", "/workspace/dashboard/dist"]
