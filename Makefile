.DEFAULT_GOAL := help
.PHONY: help test verify check deploy

help:
	@$(info make test     No tests are implemented yet.)
	@$(info make verify   No verification job is connected yet. Check is an alias.)
	@$(info make deploy   No deployment path is configured.)
	@$(info See docs/omnibus.md for the implementation roadmap.)

check: verify

test:
	@$(error No test suite is available yet. See docs/omnibus.md)

verify:
	@$(error No verification job is available yet. See docs/omnibus.md)

deploy:
	@$(error This private project has no deployment path)
