lint:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest

# Also runs the tests that need the network and a running model
test-all:
	uv run pytest -m ""

# Dependencies used by the Hugging Face Space
requirements:
	uv export --quiet --no-dev --no-hashes --no-emit-project -o requirements.txt

security-check:
	mkdir -p temp
	uv pip compile pyproject.toml --python-version 3.14 --generate-hashes -o temp/requirements.txt
	- uvx --python 3.14 pysentry-rs --format json --output temp/pysentry_check.json temp/
	@uv run --no-project --python 3.14 scripts/pysentry_summary.py temp/pysentry_check.json
	- uvx --python 3.14 pip-audit --disable-pip --format json -r temp/requirements.txt --output temp/pip_audit_check.json
	@uv run --no-project --python 3.14 scripts/pip_audit_summary.py temp/pip_audit_check.json
