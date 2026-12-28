.DEFAULT_GOAL := help
.PHONY: help test verify check deploy box-test

OMP_NUM_THREADS ?= 1
MKL_NUM_THREADS ?= 1
PYTEST_ARGS ?= -q -rfEs
# pytest-xdist processes, each on OMP_NUM_THREADS threads; 0 runs the suite in one process. CI sets 2
# and leaves out the tests that must run alone (ci.yml). Never auto, which takes every core.
PYTEST_WORKERS ?= 0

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
	@if command -v $(CC) >/dev/null; then $(MAKE) cpu-loops; else echo "No C compiler, so we skip the tests of the C loops"; fi
	uv sync --locked --extra metrics
	@uv run --locked --offline --no-sync python -I -c 'import platform, torch; print("Python", platform.python_version(), "(.python-version $(shell cat .python-version)) Torch", torch.__version__)'
	OMP_NUM_THREADS="$(OMP_NUM_THREADS)" MKL_NUM_THREADS="$(MKL_NUM_THREADS)" uv run --locked --offline --no-sync python -m pytest -n $(PYTEST_WORKERS) $(PYTEST_ARGS) || { echo "FAIL make box-test: pytest exit $$?" >&2; exit 1; }

# A skipped test also exits 0, so these targets require the line "1 passed".
# $(1) is the Python to run and $(2) the test.
ONE_PASSED = log=$$(mktemp); status=0; $(1) -m pytest -q -rs --color=no $(2) > "$$log" 2>&1 || status=$$?; cat "$$log"; \
	{ test $$status = 0 && grep -Eq '^1 passed(, [0-9]+ warnings?)? in ' "$$log"; } || { echo "FAIL $@: expected exactly one passed test" >&2; exit 1; }
TORCHZIMTOHRLI_TEST_INDUCTOR ?= 1

.PHONY: default-compiler
default-compiler:
	uv sync --locked --extra metrics
	export TORCHZIMTOHRLI_TEST_INDUCTOR="$(TORCHZIMTOHRLI_TEST_INDUCTOR)"; \
	$(call ONE_PASSED,uv run --locked --offline --no-sync python,tests/test_compile_and_dtype.py::test_compiled_step_runs_with_the_default_compiler)

# The documented compiled Jacobian limit, on an older PyTorch than uv.lock pins.
# The wheel below is for CPython 3.13 on x86-64 Linux.
.PHONY: compiled-limit
compiled-limit:
	@test -n "$(TORCH)" && test -n "$(TORCH_SHA256)" || { echo "BLOCKED set TORCH and TORCH_SHA256" >&2; exit 2; }
	@# As in box-test: a caller that sets UV_PYTHON, such as CI or a devbox, has chosen the interpreter.
	set -e; test -n "$${UV_PYTHON:-}" || uv python install; \
	export UV_PROJECT_ENVIRONMENT="$$(mktemp -d)/venv"; py="$$UV_PROJECT_ENVIRONMENT/bin/python"; \
	uv sync --locked --extra metrics; \
	uv --no-config pip install --python "$$py" --no-index --no-deps --require-hashes \
		"torch @ https://download-r2.pytorch.org/whl/cpu/torch-$(TORCH)%2Bcpu-cp313-cp313-manylinux_2_28_x86_64.whl#sha256=$(TORCH_SHA256)"; \
	"$$py" -I -c 'import sys, torch; print(sys.version, torch.__version__); assert torch.__version__ == "$(TORCH)+cpu"'; \
	$(call ONE_PASSED,"$$py",tests/test_compile_and_dtype.py::test_compiled_jacobian_is_right_or_refused)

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
	@echo "make compile-times times first and later calls with and without torch.compile, on a Linux devbox with g++ and Python headers."
	@echo "make cpu-loops compiles the C sample loops of this system into the source tree."
	@echo "make google-replay CASE=FILE scores the saved Google comparisons in a weekly job log again."
	@echo "make decision-margins measures on a Linux devbox how often rounding could change the alignment path."
	@echo "make lock refreshes uv.lock with the reviewed installer."
	@echo "make check-deps checks update rules. make audit queries GitHub and OSV for advisories."
	@echo "make default-compiler and make compiled-limit TORCH=X TORCH_SHA256=Y each require one torch.compile test to pass, on Linux."
	@echo "make cite prints BibTeX for this commit. make update-citation refreshes the citation."

COMPILE_TIMES_THREADS ?= 1 8
COMPILE_TIMES_ARGS ?=
.PHONY: compile-times
compile-times:
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make compile-times runs on a Linux devbox or CI worker, not $$(uname -s); run it through devbox run" >&2; exit 2; }
	@$(MAKE) cpu-loops
	@uv sync --quiet --locked --extra metrics
	@grep -m1 'model name' /proc/cpuinfo
	@set -e; for threads in $(COMPILE_TIMES_THREADS); do for backward in "" --backward; do \
		uv run --locked --offline --no-sync python -I benchmarks/compile_times.py --threads $$threads $$backward $(COMPILE_TIMES_ARGS); done; done

.PHONY: cpu-loops
cpu-loops:
	@python3 -I tools/build_cpu_loops.py $(CC)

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
