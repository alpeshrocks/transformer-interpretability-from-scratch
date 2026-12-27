.PHONY: setup lint typecheck test check results demo report

export TORCH_THREADS ?= 4

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

# Regenerates every number in the README (CPU only, about 25 minutes on a laptop).
results:
	uv run interp handbuilt
	uv run interp induction
	uv run interp topics
	uv run interp report

report:
	uv run interp report

demo:
	uv run interp demo | tee docs/demo.txt
