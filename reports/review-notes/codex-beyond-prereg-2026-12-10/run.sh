#!/usr/bin/env bash
cd /mounts/Users/cisintern/lorenzo/repos/llm-jb
/mounts/Users/cisintern/lorenzo/.local/bin/codex exec --sandbox read-only -o reports/review-notes/codex-beyond-prereg-2026-12-10/codex_round39.md - < reports/review-notes/codex-beyond-prereg-2026-12-10/prompt_round39.md > reports/review-notes/codex-beyond-prereg-2026-12-10/round39.log 2>&1
echo "EXIT $?" >> reports/review-notes/codex-beyond-prereg-2026-12-10/round39.log
