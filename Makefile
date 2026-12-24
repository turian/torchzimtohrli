.DEFAULT_GOAL := help
.PHONY: help test verify check deploy box-test

OMP_NUM_THREADS ?= 1
MKL_NUM_THREADS ?= 1
PYTEST_ARGS ?= -q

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
	uv sync --locked --extra metrics
	OMP_NUM_THREADS="$(OMP_NUM_THREADS)" MKL_NUM_THREADS="$(MKL_NUM_THREADS)" uv run --locked --offline --no-sync python -m pytest $(PYTEST_ARGS)

deploy:
	@echo "BLOCKED publication requires independent qualification and approval" >&2; exit 2

.PHONY: maintenance-help
help: maintenance-help
maintenance-help:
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
.PHONY: real-audio-setup real-audio-check real-audio-timing real-audio real-audio-stage
help: real-audio-help
.PHONY: real-audio-help
real-audio-help:
	@echo "make real-audio-check rehearses the real-audio gradient test on synthetic audio, on a Python devbox."
	@echo "make real-audio-timing times each arm on synthetic audio, on a Python devbox."
	@echo "make real-audio-stage STAGE=NEW_DIR fetches ODAQ and keeps private excerpts outside the checkout, for devbox -data-in."
	@echo "make real-audio runs the test on the private excerpts in DEVBOX_DATA_DIR. It takes hours."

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

real-audio-stage: check-uv
	@test -n "$(STAGE)" || { echo "set STAGE to a new private directory"; exit 2; }
	@umask 077; PYTHONPATH=. uv run --no-project --python 3.13 --with numpy==2.5.5 python experiments/real-audio/stage.py "$(STAGE)"

real-audio: real-audio-setup
	@$(REAL_AUDIO)/study.py check
	@$(REAL_AUDIO)/study.py run "$(DEVBOX_DATA_DIR)/clips.npz" "$(DEVBOX_OUT_DIR)/rows.jsonl"
