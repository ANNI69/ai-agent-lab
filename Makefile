.PHONY: install lint test eval ask

install:
	pip install -r requirements.txt -r requirements-dev.txt

lint:
	ruff check .

test:
	pytest

eval:
	python -m evals.run_eval

ask:
	python -m agentlab "$(Q)"
