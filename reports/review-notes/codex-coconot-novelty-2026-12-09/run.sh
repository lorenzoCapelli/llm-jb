#!/usr/bin/env bash
cd /mounts/Users/cisintern/lorenzo/repos/llm-jb
/mounts/Users/cisintern/lorenzo/.local/bin/codex exec --sandbox read-only -o reports/review-notes/codex-coconot-novelty-2026-12-09/codex_round37.md - < reports/review-notes/codex-coconot-novelty-2026-12-09/prompt_round37.md > reports/review-notes/codex-coconot-novelty-2026-12-09/round37.log 2>&1
echo "EXIT $?" >> reports/review-notes/codex-coconot-novelty-2026-12-09/round37.log
