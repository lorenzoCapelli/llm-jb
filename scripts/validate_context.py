#!/usr/bin/env python3
"""Validate ARCA links and observed evidence integrity without ML dependencies."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    'AGENTS.md', 'CLAUDE.md', 'framework.yaml', 'context/STATE.md', 'context/NEXT.md',
    'context/MAP.md', 'research/CHARTER.md', 'research/FINDINGS.md',
    'research/CONTRADICTIONS.md', 'research/LAB_NOTEBOOK.md', 'experiments/REGISTRY.csv',
    'artifacts/manifest.jsonl', 'data/registry.yaml', 'paper/CLAIMS.md',
    'paper/REPRODUCIBILITY.md',
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validate(root: Path) -> list[str]:
    errors: list[str] = []

    def local_file(value: str) -> Path | None:
        path = root / value
        if not path.resolve().is_relative_to(root.resolve()):
            errors.append(f'path escapes repository: {value}')
            return None
        if not path.is_file():
            errors.append(f'missing file: {value}')
            return None
        return path

    for rel in REQUIRED:
        local_file(rel)
    if errors:
        return errors
    try:
        with (root / 'experiments/REGISTRY.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        experiments = {}
        evidence_owner = {}
        for row in rows:
            eid = row['experiment_id']
            if not re.fullmatch(r'E-\d{4}', eid) or eid in experiments:
                errors.append(f'invalid or duplicate experiment ID: {eid}')
            experiments[eid] = row
            if row.get('archive_tag'):  # files live in that git tag, not on this branch
                continue
            report = local_file(row['report_path'])
            config = local_file(row['config_path'])
            if config and row['status'] == 'historical_provenance_incomplete':
                metadata = json.loads(config.read_text())
                if metadata['experiment_id'] != eid or metadata['publication_ready']:
                    errors.append(f'{eid}: inconsistent historical status')
                if metadata['git_commit'] != (row['git_commit'] or None):
                    errors.append(f'{eid}: registry commit differs from metadata')
                if report and eid not in report.read_text():
                    errors.append(f'{eid}: report lacks experiment ID')
                metrics_path = local_file(str(config.parent.relative_to(root) / 'metrics.json'))
                if metrics_path:
                    metrics = json.loads(metrics_path.read_text())
                    if metrics['experiment_id'] != eid or metrics['evidence_files'] != metadata['evidence_files']:
                        errors.append(f'{eid}: metric evidence index differs from metadata')
                for rel, expected in metadata['config_sha256_observed'].items():
                    path = local_file(rel)
                    if path and sha256(path) != expected:
                        errors.append(f'{eid}: config hash changed: {rel}')
                for rel in metadata['evidence_files']:
                    local_file(rel)
                    if rel in evidence_owner:
                        errors.append(f'evidence assigned twice: {rel}')
                    evidence_owner[rel] = eid
        datasets = json.loads((root / 'data/registry.yaml').read_text())['datasets']
        dataset_ids = {d['dataset_id'] for d in datasets}
        for dataset in datasets:
            if dataset.get('fingerprint'):
                path = local_file(dataset['local_or_remote_uri'])
                if path and sha256(path) != dataset['fingerprint']:
                    errors.append(f"dataset hash changed: {dataset['dataset_id']}")
        split_hash = next(d['fingerprint'] for d in datasets if d['dataset_id'] == 'D-0002')
        for row in rows:
            if row['status'] == 'historical_provenance_incomplete' and not row.get('archive_tag'):
                config = root / row['config_path']
                if config.is_file() and json.loads(config.read_text())['split_sha256_observed'] != split_hash:
                    errors.append(f"{row['experiment_id']}: inconsistent split fingerprint")
        artifact_ids = set()
        manifested = {}
        for line in (root / 'artifacts/manifest.jsonl').read_text().splitlines():
            item = json.loads(line)
            aid = item['artifact_id']
            if aid in artifact_ids:
                errors.append(f'duplicate artifact ID: {aid}')
            artifact_ids.add(aid)
            if item['experiment_id'] not in experiments:
                errors.append(f'{aid}: unknown experiment')
            for eid in item.get('related_experiment_ids', []):
                if eid not in experiments:
                    errors.append(f'{aid}: unknown related experiment {eid}')
            if not set(item['dataset_ids']) <= dataset_ids:
                errors.append(f'{aid}: unknown dataset')
            if experiments.get(item['experiment_id'], {}).get('archive_tag'):
                continue
            if item['type'] == 'historical_evidence':
                rel = item['uri_or_path']
                if rel in manifested:
                    errors.append(f'duplicate evidence artifact: {rel}')
                manifested[rel] = item['experiment_id']
                path = local_file(rel)
                if path and (sha256(path) != item['sha256'] or path.stat().st_size != item['size_bytes']):
                    errors.append(f'evidence hash/size changed: {rel}')
            elif item['type'] != 'local_collection':
                errors.append(f'{aid}: unsupported artifact type')
        if manifested != evidence_owner:
            errors.append('manifest evidence ownership differs from experiment records')
        findings = (root / 'research/FINDINGS.md').read_text()
        claims = (root / 'paper/CLAIMS.md').read_text()
        known_findings = set(re.findall(r'\bF-\d{3}\b', findings))
        for ref in set(re.findall(r'\bF-\d{3}\b', claims)) - known_findings:
            errors.append(f'unknown finding in claims: {ref}')
        for text in [findings, claims, (root / 'research/CONTRADICTIONS.md').read_text()]:
            for ref in set(re.findall(r'\bE-\d{4}\b', text)) - experiments.keys():
                errors.append(f'unknown experiment reference: {ref}')
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        errors.append(f'invalid record: {exc}')
    return errors


if __name__ == '__main__':
    failures = validate(ROOT)
    for failure in failures:
        print(f'ERROR: {failure}')
    print('context validation: FAIL' if failures else 'context validation: OK')
    sys.exit(bool(failures))
