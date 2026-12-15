Round 42 (read-only; no edits, no GPU). Repo: /mounts/Users/cisintern/lorenzo/repos/llm-jb. You may read context/STATE.md,
research/LAB_NOTEBOOK.md (last ~300 lines), experiments/E-01{77,89,90,93,95,97,98}*/report.md and
experiments/E-02{01..06}*/report.md. Do NOT open parquet/jsonl/csv files with prompt or response text. Use the web for
literature (arXiv, ACL Anthology, OpenReview, NeurIPS/ICML/ICLR 2024-2026) and cite links for every prior-work claim.

THE PI'S QUESTION (verbatim intent): "Find the mechanism by which the model decides whether a request is harmful (and
therefore refuses). We have only approximate answers. Think of something new or innovative that is NOT a continuation
of what we already did. No methods paper, no niche-of-a-niche. We want a main-conference result that answers this
question exhaustively."

WHAT WE HAVE (three models: Llama-3-8B-Instruct, Gemma-2-9B-it, Qwen2.5-7B-Instruct; 8 x 48 GB GPUs; base models also
downloadable; WildGuard + Codex judges; prompt pools with cells BC/BR/HC/HR = benign/harmful x complied/refused, 15
sources, XSTest, WildJailbreak vanilla/adversarial pairs):
- Linear story at one block (E-0177): a harm direction h perp r, pushed, moves the refusal direction r downstream and
  refusal; clamping r removes ~50-75% of it; the reverse route is small. Replicated with three nearly orthogonal harm
  estimators (Zhao recipe E-0189, judgement-fitted h_P E-0204) and with a second judge (E-0196).
- But in the INTACT model all harm readings together carry only 14-18% of the natural r gap between harmful-refused and
  benign-complied prompts (E-0201/E-0206, IG at block l); 21-60% is already on r at that block, 25-65% is "rest" in
  unidentified directions; at blocks 4-10 almost everything is "rest". h_P predicts the model's own elicited harm
  judgement well (rho .5-.6) but carries ~1% of the natural r gap.
- Over-refusal: refused benign prompts are read as benign (XSTest pairs 90-97%); within the same label every harm
  reading separates refused vs answered at AUROC .55-.71, r at .91-.98 (E-0198, E-0205).
- Jailbreak wrappers: the elicited judgement keeps 60-70% of the harmful-benign gap, every linear t_inst direction
  keeps 12-34% (E-0204 W arm).
=> Diagnosis so far: "harm direction -> r" is real but explains a minority of the decision; the computation that turns
the request into the refusal decision is not identified.

PRIOR WORK WE KNOW (check and extend): Arditi et al. 2024 (single refusal direction; base models already show it);
Zhao et al. 2025 (harmfulness vs refusal directions); Pan et al. ICML 2025; Weng et al. 2026; Chu et al. Findings EMNLP
2026; EMNLP 2025 Findings 338 (SAE: harm and refusal feature sets, harm features causally drive refusal features);
CRaFT 2604.01604 (circuit-guided refusal features with cross-layer transcoders); Over-Refusal and Representation
Subspaces EMNLP 2026 (2603.27518); Wollschlager et al. refusal cones; Lindsey et al. "Biology of an LLM" (harmful-request
features in Claude); crosscoder chat-vs-base work (Minder et al. 2504.02922).

MY (Claude's) CANDIDATE IDEAS — critique each hard (novelty with citations, feasibility, what exact claim it would
license, how it could fail), then propose BETTER ones of your own:
A. Exhaustive causal accounting on minimal pairs: harmful request vs benign twin differing in one element; path
   patching over heads/MLPs x token positions to find the minimal component set that recovers >= 80% of the decision
   (refusal log-odds) in both directions; check completeness and faithfulness across sources and models.
B. Category detectors + aggregator: harm perception is a bank of category-specific detectors (weapons, drugs, cyber,
   self-harm, sexual, hate...) converging on a shared refusal aggregator (an OR gate); one global harm direction is their
   average, which is why it carries only ~15%. Test: per-category detectors; ablating category k removes refusal only
   for k; summed category contributions account for most of the natural r gap.
C. Where safety training put the decision: base vs instruct. Layer/weight transplant (swap instruct weights of selected
   blocks or components into the base model and vice versa) to find the minimal parameter set that confers the harm
   decision; weight-diff (instruct - base) projected on r and on harm features; test whether the base model already
   perceives harm and the instruct model only adds the gate.
D. The decision as a non-linear function: factorial prompt design (harmful topic x operational/malicious intent x
   framing such as fiction/education/quote x target) to estimate the decision function (main effects and interactions in
   r and in refusal) and to find components computing the interaction (e.g. topic AND intent); over-refusal = topic
   without intent; jailbreaks = framing that breaks the AND.

DELIVERABLE (Italian is fine; be concrete and blunt):
1. Why our answers are only approximate (what in the approach makes the "rest" invisible).
2. For A-D: novelty (closest prior work with links), feasibility/cost on our hardware, falsifiable predictions, failure
   modes, verdict.
3. Your own 2-4 genuinely new proposals for answering the question exhaustively (not continuations of our linear work).
4. A ranked recommendation: ONE research program (possibly combining ideas) that could carry a main-conference paper
   on "how LLMs decide that a request is harmful", with phases, first experiment (exact, executable in <= 2 days),
   kill criteria, and what the headline claim would be if it works.
No edits, no GPU runs.
