#!/usr/bin/env bash
# usage: run.sh <round_tag> <prompt_file>
cd /mounts/Users/cisintern/lorenzo/repos/llm-jb
D=reports/review-notes/codex-publication-decision-2026-12-17
/mounts/Users/cisintern/lorenzo/.local/bin/codex exec --sandbox read-only -o $D/$1_codex.md - < $2 > $D/$1.log 2>&1
echo "EXIT $?" >> $D/$1.log
