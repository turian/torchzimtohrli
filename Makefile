.DEFAULT_GOAL := help
.PHONY: help test verify check deploy box-test

OMP_NUM_THREADS ?= 1
MKL_NUM_THREADS ?= 1
PYTEST_ARGS ?= -q -rfEs

help:
	@echo "make test and make verify (alias check) wait for the GitHub CPU and distribution checks."
	@echo "These require bakery ci-wait, GitHub read access and a pushed commit. See docs/packaging.md."
	@echo "make box-test installs the locked environment with uv and runs pytest on a Linux devbox or CI worker."
	@echo "Deployment is disabled pending independent release qualification."

test verify:
	@command -v bakery >/dev/null || { echo "BLOCKED install bakery to read hosted CI" >&2; exit 2; }
	@bakery ci-wait -workflow ci

check: verify

box-test:
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make box-test runs on a Linux devbox or CI worker, not $$(uname -s); run it through devbox run or use make test" >&2; exit 2; }
	@command -v uv >/dev/null || { echo "BLOCKED install uv before running make box-test" >&2; exit 2; }
	@# A caller that sets UV_PYTHON, such as CI or a devbox, has chosen the interpreter.
	test -n "$${UV_PYTHON:-}" || uv python install
	uv sync --locked --extra metrics
	@uv run --locked --offline --no-sync python -I -c 'import platform, torch; print("Python", platform.python_version(), "(.python-version $(shell cat .python-version)) Torch", torch.__version__)'
	OMP_NUM_THREADS="$(OMP_NUM_THREADS)" MKL_NUM_THREADS="$(MKL_NUM_THREADS)" uv run --locked --offline --no-sync python -m pytest $(PYTEST_ARGS) || { echo "FAIL make box-test: pytest exit $$?" >&2; exit 1; }

deploy:
	@echo "BLOCKED publication requires independent qualification and approval" >&2; exit 2

.PHONY: decision-margins
decision-margins: PYTEST_ARGS = -q -s tests/test_decision_margins.py
decision-margins: box-test
	OMP_NUM_THREADS="$(OMP_NUM_THREADS)" uv run --locked --offline --no-sync python -m tools.decision_margins $(MARGIN_ARGS)

.PHONY: google-replay
google-replay:
	@test -n "$(CASE)" || { echo "BLOCKED set CASE to a weekly job log or a file with its saved comparison lines" >&2; exit 2; }
	@uv sync --quiet --locked --extra metrics
	@OMP_NUM_THREADS="$(OMP_NUM_THREADS)" MKL_NUM_THREADS="$(MKL_NUM_THREADS)" uv run --locked --offline --no-sync python -I tools/weekly/replay.py "$(CASE)"

.PHONY: maintenance-help
help: maintenance-help
maintenance-help:
	@echo "make google-replay CASE=FILE scores the saved Google comparisons in a weekly job log again."
	@echo "make decision-margins measures on a Linux devbox how often rounding could change the alignment path."
	@echo "make lock refreshes uv.lock with the reviewed installer."
	@echo "make check-deps checks update rules. make audit queries GitHub and OSV for advisories."
	@echo "make cite prints BibTeX for this commit. make update-citation refreshes the citation."

.PHONY: cite update-citation check-deps audit check-uv
cite update-citation check-deps audit: check-uv
check-uv:
	@test "$$(uv --version | cut -d' ' -f2)" = "0.13.10" || { echo "Expected uv 0.13.10" >&2; exit 2; }

cite:
	@uv run --no-build --script tools/citation.py --bibtex

update-citation:
	@uv run --no-build --script tools/citation.py --write

check-deps:
	@uv run --no-build --script scripts/dependencies.py

audit:
	@uv run --no-build --script scripts/dependencies.py --audit

.PHONY: lock
lock: check-uv
	@uv lock

REAL_AUDIO := export PYTHONPATH=src:.; .venv/bin/python -W ignore experiments/real-audio
.PHONY: real-audio-setup real-audio-check real-audio-timing real-audio
help: real-audio-help
.PHONY: real-audio-help
real-audio-help:
	@echo "make real-audio-check rehearses the real-audio gradient test on synthetic audio, on a Python devbox."
	@echo "make real-audio-timing times each arm on synthetic audio, on a Python devbox."
	@echo "make real-audio fetches ODAQ and runs the test, on a devbox that can read Hugging Face. It takes hours."

real-audio-setup:
	@uv sync --locked --no-dev --no-install-project
	@uv pip install --no-config --python .venv --no-deps --only-binary :all: --require-hashes -r experiments/real-audio/requirements.txt

real-audio-check: real-audio-setup
	@tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; pids=; \
	($(REAL_AUDIO)/study.py check) & pids="$$pids $$!"; \
	($(REAL_AUDIO)/descend.py controls) & pids="$$pids $$!"; \
	(($(REAL_AUDIO)/study.py fake "$$tmp/clips.npz") && ($(REAL_AUDIO)/study.py rehearse "$$tmp/clips.npz" "$$tmp/rows.jsonl")) & pids="$$pids $$!"; \
	status=0; for pid in $$pids; do wait $$pid || status=1; done; exit $$status

real-audio-timing: real-audio-setup
	@pids=; for k in 0 1 2 3 4 5 6; do \
	    ($(REAL_AUDIO)/descend.py timing $$k) & pids="$$pids $$!"; done; \
	status=0; for pid in $$pids; do wait $$pid || status=1; done; exit $$status

# The recordings and per-item results stay on the box and are deleted with it. We print only averages.
real-audio: real-audio-setup
	@$(REAL_AUDIO)/study.py check
	@umask 077; private=$$(mktemp -d); \
	($(REAL_AUDIO)/stage.py "$$private/odaq") && ($(REAL_AUDIO)/study.py run "$$private/odaq/clips.npz" "$$private/rows.jsonl")

.PHONY: box-wheel
help: box-wheel-help
.PHONY: box-wheel-help
box-wheel-help:
	@echo "make box-wheel builds the sdist and wheel and checks both installations on a Linux devbox or CI worker."

# The build and installation checks of the CI workflow. The printed manifest and its digest are the receipt.
box-wheel:
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make box-wheel runs on a Linux devbox or CI worker, not $$(uname -s); run it through devbox run" >&2; exit 2; }
	@command -v uv >/dev/null || { echo "BLOCKED install uv before running make box-wheel" >&2; exit 2; }
	test -n "$${UV_PYTHON:-}" || uv python install
	uv sync --locked --extra metrics
	build=$$(mktemp -d)/package-build && \
	    UV_PROJECT_ENVIRONMENT="$$build" uv sync --locked --offline --only-group build && \
	    uv build --offline --no-build-isolation --python "$$build/bin/python" --sdist && \
	    uv build --offline --no-build-isolation --python "$$build/bin/python" --wheel dist/*.tar.gz --out-dir dist
	OMP_NUM_THREADS="$(OMP_NUM_THREADS)" MKL_NUM_THREADS="$(MKL_NUM_THREADS)" uv run --locked --offline --no-sync python -I tools/check_dist.py
