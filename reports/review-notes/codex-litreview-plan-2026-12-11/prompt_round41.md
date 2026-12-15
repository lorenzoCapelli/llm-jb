Round 41 (read-only; no edits, no GPU). Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb.
You may read: "reports/Letteratura dannosità e rifiuto.md" (literature review, Italian, 2026-12-11), context/STATE.md,
context/NEXT.md, paper/CLAIMS.md, paper/PROPOSAL.md, research/FINDINGS.md, experiments/REGISTRY.csv, and report.md /
experiment.yaml / small metrics json of experiments E-0158, E-0160, E-0177, E-0178, E-0184, E-0186..E-0191, plus
paper/report/main.tex and paper/report/custom.bib. Do NOT open parquet/jsonl/csv files containing prompt or response
text (REGISTRY.csv is fine). Do not trust my summaries: check them against the files.

CONTEXT. Paper target: ACL 2027 via ARR, deadline 4 January 2027 (~3 weeks). Three models (Llama-3-8B-Instruct,
Gemma-2-9B-it, Qwen2.5-7B-Instruct). Core results: E-0177 (frozen, preregistered confirmation on a held-out reserve):
pushing h perp r raises downstream r beyond equal-norm randoms (C3), clamping r attenuates h-induced refusal (C4),
reverse/forward share <= .09 vs forward .50-.75 (C5). E-0189: Zhao-recipe direction h_Z perp r reproduces the coupling
while decoding harm near chance at fixed refusal (claim 4). Endpoint is WildGuard response-refusal on 512-token greedy
generations.

The literature review concludes: claim 1 (harm feeds refusal) is now expected by the field (Safety Relay, DBDI, CAST,
Chu et al., Wollschläger "orthogonal != independent"); novelty sits in claim 3 (quantified reverse share with equal-norm
randoms and r clamp), claim 4 (steering-good/probe-poor, an interpretability illusion on the steering side), claim 6
(source-independent downstream r gain) and the preregistered design. Main exposure: the WildGuard endpoint on steered
text (kappa .61 vs humans in SORRY-Bench, never validated on steered/degenerate output).

DECISION (PI): the blinded human audit WP-B will NOT be done. Treat this as fixed; do not argue for reinstating it, but
tell us what the paper must then say and what non-human checks best substitute for it.

PROPOSED PLAN (mine, to be criticised):
P1. Stop the mechanistic line for the paper: E-0191 (joint h + h_Z push, Llama, sub-additive) recorded as exploratory
    F-039, no follow-up; PLAN-028 phase 2 (SVD of the gradient map, E-0190) after submission.
P2. Endpoint sensitivity on existing E-0177 generations: recompute C3-C5 (a) excluding degenerate outputs (current flag
    gives <= .5% degeneration), (b) with a second scorer: substring refusal (CPU) and LlamaGuard or another judge (~1
    GPU hour); report agreement matrices WildGuard vs other scorers by condition.
P3. Write up E-0160 (elicited harm judgement under h vs r steering, Llama only; run, results in ~/e0160/out, never
    written; NEXT.md says rule 1 SUPPORTED, rule 2 CONTRADICTED: r moves the elicited judgement more than h). Decide
    whether to extend to Gemma/Qwen and to h_Z as a direct answer to Zhao §3.5 judgement-inversion test.
P4. Claim 6: per-model decomposition of the downstream r shift into attention vs MLP writes per block (prefill only,
    few GPU hours), because Cheng et al. (EMNLP 2026) say steering acts mostly through attention OV; currently only a
    Qwen MLP freeze (E-0187). If not clean, claim 6 goes to the appendix.
P5. CPU checks: full distribution of random-direction effects per dose (not only the mean); orthogonality of h perp r
    under a whitened inner product (Park, Choe, Veitch).
P6. Manuscript: reframe claim 1 as controlled confirmation; centre claims 3 and 4 (Makelov/Sutter/Sadeghi framing);
    distinguish our causal "reverse" from Chowdhury's donor-swap "reverse transfer"; add missing must-cite entries and
    deduplicate custom.bib.

QUESTIONS.
1. Is the literature review's diagnosis right, given what the repository actually shows? Anything it over- or
   under-states (e.g. is claim 3 really new vs Zhao, Safety Relay, Yeo et al.; is claim 4 robust given E-0189's C2 and
   kappa_Z numbers)?
2. Without WP-B, how exposed is the paper and what exact limitation wording is needed? Which of P2-P5 best substitutes
   for human validation, and what is missing (e.g. a different judge family, per-class confusion against substring,
   degeneration metrics like repetition/distinct-n, length-matched checks)?
3. Critique P1-P6: what would you drop, add or reorder given 3 weeks and a shared GPU? For each kept item give cost,
   the result that would change the paper, and whether it must be preregistered.
4. E-0160: given its preregistered rules and outcome, how should it enter the paper (or not), and is extending it worth
   it before the deadline?
5. Give a ranked final plan (max 5 items) and one exact next action.
Answer in English, concise, labelling statements FACT / INTERPRETATION / HYPOTHESIS / RECOMMENDATION, with file paths.
