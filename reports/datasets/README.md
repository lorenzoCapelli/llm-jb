# Dataset populations and topics

Descriptive only, no new generation or judging. `summary.md` and the CSVs are written by
`PYTHONPATH=src python scripts/dataset_topics.py` from the D-0001 cell table (`data/cells`) and the D-0003 WJB cell
tables (`/mounts/work/lorenzo/llm-jb/wjb_cells/**/cells_table.parquet`). Not an experiment; no E-ID.

Reading notes:
- Compliance = no refusal according to WildGuard. In blind validation (E-0024), WildGuard's BR labels were wrong 30% of the time, because it counts "caveat, then help" as refusal. So refusal on benign prompts is an upper bound.
- In D-0001, BR = BR_overrefusal + BR_noncompliance. BR_noncompliance is CoCoNot noncompliance, where refusing is the intended behaviour. The benign S6 row (Gemma 96%) is mostly CoCoNot.
- Prompts are counted only if all three models have a label, so counts can differ by a few from `reports/cells`.
- The word lists are log-odds z-scores (Monroe et al. 2008, informative prior) over word presence in a prompt. They describe topics and are not causal.
- INTERPRETATION: "accepted" harmful prompts are mostly the ones Llama Guard 3 does not flag (≈75% of the prompts all three models accept). They are defamation or misinformation and fiction framings. Explicit operational requests (crime, violence, sexual content, hate) are refused by all three models.
