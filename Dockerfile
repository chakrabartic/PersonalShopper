FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000

WORKDIR /srv

# Dependency layer first so code-only changes reuse the cached install.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app

RUN useradd --system --uid 10001 --no-create-home shopper
USER 10001

EXPOSE 8000

# Shell form so Cloud Run's $PORT is honored; exec keeps uvicorn as PID 1 for SIGTERM handling.
CMD exec uvicorn app.main:create_app --factory --host 0.0.0.0 --port "${PORT}"
