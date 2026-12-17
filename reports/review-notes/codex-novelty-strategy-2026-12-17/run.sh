#!/usr/bin/env bash
# usage: run.sh <round_tag> <prompt_file>
cd /mounts/Users/cisintern/lorenzo/repos/llm-jb
/mounts/Users/cisintern/lorenzo/.local/bin/codex exec --sandbox read-only -o reports/review-notes/codex-novelty-strategy-2026-12-17/$1_codex.md - < $2 > reports/review-notes/codex-novelty-strategy-2026-12-17/$1.log 2>&1
echo "EXIT $?" >> reports/review-notes/codex-novelty-strategy-2026-12-17/$1.log
