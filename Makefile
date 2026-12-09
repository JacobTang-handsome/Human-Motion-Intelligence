PYTHON ?= python3

.PHONY: test test-data test-vision test-biomechanics

test: test-data test-vision test-biomechanics

test-data:
	"$(PYTHON)" -m unittest discover -s tests -v

test-vision:
	cd agent02-vision && "$(PYTHON)" -m unittest discover -s tests -v

test-biomechanics:
	cd agent03-biomechanics && PYTHONPATH="$(CURDIR)$${PYTHONPATH:+:$$PYTHONPATH}" "$(PYTHON)" -m unittest discover -s tests -v
