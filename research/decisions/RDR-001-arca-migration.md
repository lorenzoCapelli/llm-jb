# RDR-001 — ARCA adoption (2026-10-29)

DECISION: Put the portable ARCA core at the repository root. Keep runnable source, configs, datasets and generated-report locations stable. Move the complete prior plan into research/plans/active and leave a root pointer.

Retrospective experiment IDs group existing evidence; they do not claim new runs or preregistration. Preserve recorded run_info commits where present; never substitute the migration HEAD for unknown scientific provenance. Fingerprints recorded now identify observed files only.

Keep relevant uncommitted annotation utilities. Remove duplicate template boilerplate from the working tree, including unused optional skill/hook/backend examples, empty generic src/tests scaffolding and OS metadata. Preserve the original input outside the repository as a local backup. Do not delete raw data, symlink targets, experiment failures or private credentials.

Publication claims remain blocked until the missing provenance and scientific checks are completed.
