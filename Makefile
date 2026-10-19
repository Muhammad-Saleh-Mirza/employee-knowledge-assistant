.PHONY: install test eval run docker-build docker-run fmt

install:
	python3 -m venv .venv
	. .venv/bin/activate && pip install -r requirements-dev.txt

test:
	. .venv/bin/activate && pytest -v

eval:
	. .venv/bin/activate && python -m enterprise_rag.eval.run_eval

run:
	. .venv/bin/activate && uvicorn enterprise_rag.api.main:app --reload --port 8000

docker-build:
	docker build -t employee-knowledge-assistant .

docker-run:
	docker run -p 8000:8000 employee-knowledge-assistant
