# syntax=docker/dockerfile:1
# Image de l'API ImmoPrix : dépendances minimales (sans MLflow, SHAP, DVC…) + modèle exporté.
#   docker build -t immoprix-api .
#   docker run -p 8000:8000 -e API_KEY=ma-cle immoprix-api

ARG PYTHON_VERSION=3.13

# --- Étape 1 : environnement virtuel construit avec uv ---------------------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Dépendances d'abord (couche mise en cache tant que uv.lock ne change pas)
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-default-groups --no-install-project

# Puis le code du projet, installé comme paquet (pas en mode éditable)
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-editable

# --- Étape 2 : image d'exécution, sans uv ni code source --------------------------------
FROM python:${PYTHON_VERSION}-slim-bookworm

# libgomp1 : OpenMP, requis par LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app \
    && mkdir -p /app/data && chown app:app /app/data

WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app models /app/models

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    IMMOPRIX_MODELS_DIR=/app/models \
    # Journal par défaut si DATABASE_URL n'est pas fournie (Postgres en production)
    DATABASE_URL=sqlite:////app/data/predictions.db \
    # Derrière le proxy de Render : adresse du client lue dans X-Forwarded-For (limite de débit)
    FORWARDED_ALLOW_IPS=* \
    # Render impose le port via $PORT
    PORT=8000

# Commit de l'image, affiché par /health (passé par le CD ; sur Render, RENDER_GIT_COMMIT).
# Déclaré en dernier : changer de commit ne reconstruit pas les couches précédentes.
ARG GIT_COMMIT=""
ENV GIT_COMMIT=${GIT_COMMIT}

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ['PORT']}/health\", timeout=4)"]

# Un seul processus : la limite de débit est en mémoire, et l'offre gratuite de Render a 512 Mo.
# Pas d'access log d'uvicorn : l'API écrit déjà un log JSON par requête.
CMD ["sh", "-c", "exec uvicorn immoprix.api.main:app --host 0.0.0.0 --port ${PORT} --no-access-log"]
