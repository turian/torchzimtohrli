.DEFAULT_GOAL := help
.PHONY: help test verify check deploy

check: verify

help test verify deploy:
	@go run ./cmd/project $@
