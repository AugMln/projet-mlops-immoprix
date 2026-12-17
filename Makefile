.PHONY: install data data-push mlflow-server train tune register export promote mlflow-report api ui test test-fast smoke lint format pre-commit simulate drift drift-scenarios retrain mlflow-serve compare-serving docker-build docker-run compose-up compose-down

MLFLOW_PORT ?= 5000
# Serveur MLflow local, transmis aux commandes `mlflow` (qui ne lisent pas .env)
MLFLOW_TRACKING_URI ?= http://127.0.0.1:$(MLFLOW_PORT)
export MLFLOW_TRACKING_URI

install:
	uv sync

data:
	uv run dvc repro

data-push:
	uv run dvc push

mlflow-server:
	uv run mlflow server --host 127.0.0.1 --port $(MLFLOW_PORT) --backend-store-uri sqlite:///mlflow.db --workers 1

train:
	uv run python -m immoprix.train

tune:
	uv run python -m immoprix.tuning

register:
	uv run python -m immoprix.registry

export:
	uv run python -m immoprix.export_model

# La version servie en production devient `champion` (serveur MLflow lancé)
promote:
	uv run python -m immoprix.promote

mlflow-report:
	uv run python -m immoprix.mlflow_report

api:
	uv run fastapi dev src/immoprix/api/main.py

ui:
	uv run streamlit run app/streamlit_app.py

# Tests + couverture (échoue sous le seuil fail_under de pyproject.toml)
test:
	uv run pytest --cov --cov-report=term --cov-report=xml

test-fast:
	uv run pytest -q

# Test de fumée d'une API lancée (clés lues dans API_KEY / ADMIN_API_KEY)
SMOKE_URL ?= http://127.0.0.1:8000
smoke:
	uv run python scripts/smoke_test.py --url $(SMOKE_URL)

lint:
	uv run ruff check .
	uv run ruff format --check .

pre-commit:
	uv run pre-commit run --all-files

format:
	uv run ruff format .
	uv run ruff check --fix .

# Trafic simulé vers l'API (API_URL de .env) : make simulate SCENARIO=hausse_revenus
# Scénarios : neutre, hausse_revenus, vieillissement, concentration_geo, marche_en_hausse, tous
SCENARIO ?= neutre
ROWS ?= 1000
simulate:
	uv run python -m immoprix.monitoring.simulate --scenario $(SCENARIO) --rows $(ROWS)

# Drift et performance (Evidently) des 7 derniers jours du journal -> reports/drift/
drift:
	uv run python -m immoprix.monitoring.drift

# Une analyse par scénario simulé (après make simulate SCENARIO=tous)
drift-scenarios:
	uv run python -m immoprix.monitoring.drift --scenario tous

# Réentraînement (comme retrain.yml) : drift, challenger, comparaison -> reports/retrain/
# Serveur MLflow lancé. make retrain RETRAIN_ARGS="--force --request-prefix sim-hausse_revenus-"
RETRAIN_ARGS ?=
retrain:
	uv run python -m immoprix.monitoring.retrain $(RETRAIN_ARGS)

# Champion servi par MLflow (POST /invocations), à comparer à l'API FastAPI
mlflow-serve:
	uv run mlflow models serve -m "models:/california-housing@champion" -p 5001 --env-manager local

# Serving MLflow (make mlflow-serve) vs API FastAPI (make api) -> reports/serving/
compare-serving:
	uv run python scripts/compare_serving.py

docker-build:
	docker build -t immoprix-api .

docker-run:
	docker run --rm -p 8000:8000 -e API_KEY -e ADMIN_API_KEY immoprix-api

compose-up:
	docker compose up --build -d

compose-down:
	docker compose down
