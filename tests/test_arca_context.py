"""Integrity regressions and portable-tool smoke checks; run with stdlib unittest."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('arca_validator', REPO / 'scripts/validate_context.py')
VALIDATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATOR)


class ContextIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for folder in ['context', 'research', 'experiments', 'paper', 'configs', 'reports']:
            shutil.copytree(REPO / folder, self.root / folder)
        for rel in VALIDATOR.REQUIRED:
            src, dst = REPO / rel, self.root / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        for src in REPO.glob('data/cells*/splits.parquet'):
            dst = self.root / src.relative_to(REPO)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    def test_current_records_validate(self):
        self.assertEqual(VALIDATOR.validate(self.root), [])

    def test_changed_metric_evidence_is_rejected(self):
        path = self.root / 'reports/cells/counts_by_model.csv'
        path.write_text(path.read_text() + '\n')
        self.assertTrue(any('evidence hash/size changed' in e for e in VALIDATOR.validate(self.root)))

    def test_unknown_experiment_in_claim_is_rejected(self):
        path = self.root / 'paper/CLAIMS.md'
        path.write_text(path.read_text() + '\nE-9999\n')
        self.assertTrue(any('unknown experiment reference' in e for e in VALIDATOR.validate(self.root)))

    def test_unknown_finding_in_claim_is_rejected(self):
        path = self.root / 'paper/CLAIMS.md'
        path.write_text(path.read_text() + '\nF-999\n')
        self.assertTrue(any('unknown finding' in e for e in VALIDATOR.validate(self.root)))

    def test_changed_split_is_rejected(self):
        path = self.root / 'data/cells/splits.parquet'
        path.write_bytes(path.read_bytes() + b'changed')
        self.assertTrue(any('dataset hash changed' in e for e in VALIDATOR.validate(self.root)))

    def test_duplicate_artifact_is_rejected(self):
        path = self.root / 'artifacts/manifest.jsonl'
        line = path.read_text().splitlines()[0]
        path.write_text(path.read_text() + line + '\n')
        self.assertTrue(any('duplicate artifact' in e for e in VALIDATOR.validate(self.root)))

    def test_new_experiment_and_checkpoint_without_git_or_ml(self):
        scripts = self.root / 'scripts'
        scripts.mkdir()
        for name in ['new_experiment.py', 'session_checkpoint.py', 'fingerprint.py']:
            shutil.copy2(REPO / 'scripts' / name, scripts / name)
        with (self.root / 'experiments/REGISTRY.csv').open(newline='') as stream:
            n = max(int(r['experiment_id'][2:]) for r in csv.DictReader(stream))
        result = subprocess.run([sys.executable, str(scripts / 'new_experiment.py'), 'Next baseline'],
                                cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.root / 'experiments/REGISTRY.csv').open(newline='') as stream:
            last = list(csv.DictReader(stream))[-1]
        self.assertEqual(last['experiment_id'], f'E-{n + 1:04d}')
        self.assertEqual(last['status'], 'planned')
        self.assertEqual(VALIDATOR.validate(self.root), [])
        result = subprocess.run([sys.executable, str(scripts / 'session_checkpoint.py')],
                                cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(list((self.root / 'context/session_archive').glob('checkpoint-*.md'))), 1)
        result = subprocess.run([sys.executable, str(scripts / 'fingerprint.py'),
                                 str(self.root / 'data/cells/splits.parquet')],
                                cwd=self.root, capture_output=True, text=True)
        datasets = json.loads((self.root / 'data/registry.yaml').read_text())['datasets']
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), datasets[1]['fingerprint'])


if __name__ == '__main__':
    unittest.main()
