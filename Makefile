.DEFAULT_GOAL := help
.PHONY: help test verify check deploy

help:
	@echo "make test and make verify (alias check) wait for the GitHub CPU and distribution checks."
	@echo "These require bakery ci-wait, GitHub read access and a pushed commit. See docs/packaging.md."
	@echo "Deployment is disabled pending independent release qualification."

test verify:
	@command -v bakery >/dev/null || { echo "BLOCKED install bakery to read hosted CI" >&2; exit 2; }
	@bakery ci-wait -workflow ci

check: verify

deploy:
	@echo "BLOCKED publication requires independent qualification and approval" >&2; exit 2

.PHONY: maintenance-help
help: maintenance-help
maintenance-help:
	@echo "make check-deps checks update rules. make audit queries GitHub and OSV for advisories."
	@echo "make cite prints BibTeX for this commit. make update-citation refreshes the citation."

.PHONY: cite update-citation check-deps audit
cite:
	@uv run --no-build --script tools/citation.py --bibtex

update-citation:
	@uv run --no-build --script tools/citation.py --write

check-deps:
	@uv run --no-build --script scripts/dependencies.py

audit:
	@uv run --no-build --script scripts/dependencies.py --audit
