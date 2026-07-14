.PHONY: venv install data eda train explain test api app pipeline lint format clean docker-build docker-up

VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

venv:
	python3 -m venv $(VENV)

install: venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -r requirements-dev.txt

data:
	$(PY) src/generate_data.py

eda:
	$(PY) src/eda.py

train:
	$(PY) src/train.py

explain:
	$(PY) src/explain.py

pipeline: data eda train explain

test:
	$(PY) -m pytest tests/ -v

api:
	$(PY) -m uvicorn api.main:app --reload --port 8004

app:
	$(PY) -m streamlit run app/streamlit_app.py

lint:
	$(PY) -m flake8 src api app config --max-line-length=110 --extend-ignore=E203,W503

format:
	$(PY) -m black src api app config tests run.py
	$(PY) -m isort src api app config tests run.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache catboost_info

docker-build:
	docker-compose build

docker-up:
	docker-compose up
