#!/usr/bin/env bash
cd /mounts/Users/cisintern/lorenzo/repos/llm-jb
/mounts/Users/cisintern/lorenzo/.local/bin/codex exec --sandbox read-only -o /mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/codex-decision-mechanism-2026-12-14/codex_round43.md - < /mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/codex-decision-mechanism-2026-12-14/prompt_round43.md > /mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/codex-decision-mechanism-2026-12-14/round43.log 2>&1
echo "EXIT $?" >> /mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/codex-decision-mechanism-2026-12-14/round43.log
