PYTHON ?= python3
RUN = $(PYTHON) paper/reproduce.py

.PHONY: figures smoke verify train-paper test
figures:
	$(RUN) figures
smoke:
	$(RUN) smoke
verify:
	$(RUN) verify
train-paper:
	$(RUN) train-paper --device cuda:0
test:
	$(PYTHON) -m pytest tests -q
