#!/usr/bin/env bash
cd /mounts/Users/cisintern/lorenzo/repos/llm-jb
/mounts/Users/cisintern/lorenzo/.local/bin/codex exec --sandbox read-only -o /mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/codex-litreview-plan-2026-12-11/codex_round41.md - < /mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/codex-litreview-plan-2026-12-11/prompt_round41.md > /mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/codex-litreview-plan-2026-12-11/round41.log 2>&1
echo "EXIT $?" >> /mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/codex-litreview-plan-2026-12-11/round41.log
