#!/usr/bin/env python3
"""Portable ARCA integrity check; does not scan raw data or load ML packages."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
result = subprocess.run([sys.executable, str(ROOT / 'scripts/validate_context.py')], cwd=ROOT)
print(f'ARCA check: {"OK" if result.returncode == 0 else "FAIL"} | memory=DISABLED')
raise SystemExit(result.returncode)
