.PHONY: install pull benchmark serve lint test clean

install:
	pip install -r requirements.txt

pull:
	python scripts/pull_models.py

benchmark:
	python scripts/run_benchmark.py

serve:
	uvicorn src.slm_bench.api.main:app --host 0.0.0.0 --port 8000 --reload

lint:
	ruff check src/ tests/
	black --check src/ tests/

test:
	pytest -v

clean:
	rm -f reports/*.csv reports/*.md reports/figures/*.png
	find . -type d -name __pycache__ -exec rm -rf {} +