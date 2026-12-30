UV ?= uv

.PHONY: sync lint test eval compare mutation-gate serve-mcp report promptfoo-export promptfoo-offline ts-test clean

sync:
	$(UV) sync --extra dev

lint:
	$(UV) run ruff check src tests

test:
	$(UV) run pytest -v

eval:
	$(UV) run agent-hitl eval --provider deterministic --trials 3 --gate

compare:
	$(UV) run agent-hitl compare

mutation-gate:
	$(UV) run agent-hitl mutation-gate

serve-mcp:
	$(UV) run agent-hitl serve-mcp

report:
	$(UV) run agent-hitl report --html --out reports/release_report.html

promptfoo-export:
	$(UV) run agent-hitl promptfoo-export --out promptfoo/tests.json

promptfoo-offline:
	PROMPTFOO_PYTHON=$(CURDIR)/.venv/bin/python npx promptfoo@latest eval -c promptfoo/promptfooconfig.offline.yaml --no-cache

ts-test:
	cd ts-client && npm ci && npm test

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info reports/live_traces
	rm -f *.db *.sqlite3 reports/*.trajectories.jsonl
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
