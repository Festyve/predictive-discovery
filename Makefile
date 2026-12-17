PYTHON ?= python3
MODELS ?= models
RUN ?= scratch/regenerated

.PHONY: check replay assets scale edits paper
check:
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) -m study.verify
	$(PYTHON) pilot/check.py

replay:
	$(PYTHON) -m study.replay

assets:
	$(PYTHON) -m study.assets $(MODELS) --fetch

scale:
	$(PYTHON) -m study.assets $(MODELS)
	$(PYTHON) -m study.factual $(MODELS) $(RUN)/scale
	$(PYTHON) -m study.search $(MODELS) $(RUN)/scale
	$(PYTHON) -m study.scale --source $(RUN)/scale --out $(RUN)/scale
	$(PYTHON) -m study.opportunity --scale $(RUN)/scale --out $(RUN)

edits:
	$(PYTHON) -m study.score_edits $(MODELS) $(RUN)/edits qwen
	$(PYTHON) -m study.score_edits $(MODELS) $(RUN)/edits smol
	$(PYTHON) -m study.score_edits $(MODELS) $(RUN)/edits qwen7
	$(PYTHON) -m study.edits --source $(RUN)/edits --out $(RUN)/edits --scale $(RUN)/scale

paper:
	$(PYTHON) -m study.build

.PHONY: utility utility-inference
utility:
	$(PYTHON) -m study.utility_search --out $(RUN)/utility
	$(PYTHON) -m study.utility_hints --out $(RUN)/utility

utility-inference:
	$(PYTHON) -m study.utility_generate $(MODELS) $(RUN)/utility qwen
	$(PYTHON) -m study.utility_generate $(MODELS) $(RUN)/utility smol
	$(PYTHON) -m study.utility_generate $(MODELS) $(RUN)/utility reader
	$(PYTHON) -m study.utility_search --source $(RUN)/utility --out $(RUN)/utility
	$(PYTHON) -m study.utility_hints --source $(RUN)/utility --out $(RUN)/utility

.PHONY: stress stress-inference
stress:
	$(PYTHON) -m study.stress_hints --out $(RUN)/stress
	$(PYTHON) -m study.stress_analysis --out $(RUN)/stress
	$(PYTHON) -m study.stress_switch --out $(RUN)/stress
	$(PYTHON) -m study.stress_menu --out $(RUN)/stress

stress-inference:
	$(PYTHON) -m study.stress_assets $(MODELS)
	$(PYTHON) -m study.stress_bank $(RUN)/stress
	$(PYTHON) -m study.stress_run $(MODELS) $(RUN)/stress llama32 reader
	$(PYTHON) -m study.stress_run $(MODELS) $(RUN)/stress gemma3 reader
	$(PYTHON) -m study.stress_run $(MODELS) $(RUN)/stress llama32 exact
	$(PYTHON) -m study.stress_run $(MODELS) $(RUN)/stress gemma3 exact
	$(PYTHON) -m study.stress_run $(MODELS) $(RUN)/stress llama32 reverse
	$(PYTHON) -m study.stress_run $(MODELS) $(RUN)/stress gemma3 reverse
	$(PYTHON) -m study.stress_hints --source $(RUN)/stress --out $(RUN)/stress
	$(PYTHON) -m study.stress_analysis --source $(RUN)/stress --out $(RUN)/stress
	$(PYTHON) -m study.stress_switch --source $(RUN)/stress --out $(RUN)/stress
	$(PYTHON) -m study.stress_menu --source $(RUN)/stress --out $(RUN)/stress
