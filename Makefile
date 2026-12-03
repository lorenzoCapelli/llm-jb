.PHONY: check checkpoint
check:
	python3 scripts/arca_check.py
checkpoint:
	python3 scripts/session_checkpoint.py
