FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN useradd --create-home atlasflow && chown -R atlasflow:atlasflow /app
USER atlasflow

EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn atlasflow.api:app --host 0.0.0.0 --port ${PORT:-10000} --proxy-headers --forwarded-allow-ips '*' --no-access-log"]
