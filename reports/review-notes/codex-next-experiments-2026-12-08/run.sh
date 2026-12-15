#!/usr/bin/env bash
cd /mounts/Users/cisintern/lorenzo/repos/llm-jb
/mounts/Users/cisintern/lorenzo/.local/bin/codex exec --sandbox read-only -o reports/review-notes/codex-next-experiments-2026-12-08/codex_round36.md - < reports/review-notes/codex-next-experiments-2026-12-08/prompt_round36.md > reports/review-notes/codex-next-experiments-2026-12-08/round36.log 2>&1
echo "EXIT $?" >> reports/review-notes/codex-next-experiments-2026-12-08/round36.log
