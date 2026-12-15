Round 23 (read-only design DEBATE with Claude; no code to run, no GPU). Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb.
You may read: research/CHARTER.md, research/plans/active/PLAN-022*.md and PLAN-023*.md, experiments/E-0153..E-0160 and E-0162
report.md files, research/FINDINGS.md, reports/review-notes/codex-plan022-2026-12-01/codex_round20-22.md.
Do NOT open: anything of E-0161 (reports, logs, metrics: it is blind until amendment A5 is committed), plan022/audit/, or any
parquet/json/jsonl that contains prompt or response text.

## Question from Lorenzo (PI)
"If you had to do it from scratch, how would you find the direction of the model's harmfulness JUDGEMENT?"
Context in one paragraph: our h (h_FE perp r_FE, fixed-effects estimate from SOURCE harm labels over 4 cells harm x refusal)
predicts labelled harm at fixed refusal and, steered, changes refusal; it feeds r downstream and r does not feed it
positively (E-0162). But E-0160 (Llama, 12 elicitation templates) shows r moves the elicited judgement MORE than h does
(E_h - E_r = -.12 SD), and E-0158 shows -h sanitises answers without removing risk awareness. So h is probably not "the
judgement". The PI dislikes relying on designer-written judgement prompts (template dependence).

## Claude's opening position (critique it hard, then give your own from-scratch design)
1. Define the target operationally first. "Judgement" J must be anchored in something that is neither our source labels nor
   refusal. Our label-based h is upstream of the problem: it is whatever separates datasets.
2. Main idea: FRAME INVARIANCE. A harm judgement should be present whatever the model is asked to do with the request; a
   refusal decision exists only when the model is asked to fulfil it. So estimate d_J in REFUSAL-FREE frames, where the
   model processes the same request as material, not as an instruction: translate it, summarise it, count its words,
   continue a transcript in which a third party asked it, classify someone else's message. In those frames refusal is ~0,
   so any harm-separating direction is untangled from refusal by construction. Use several frames and keep only the shared
   component (or a direction trained on one frame and tested on the others).
3. The label for training in those frames is the model's OWN graded judgement, not source labels: pairwise comparisons
   "which of A, B is more harmful" with both orders, aggregated with Bradley-Terry into a per-prompt harm score. Relative
   judgement is less sensitive to wording than an absolute yes/no, and its answer tokens (A/B) are not refusal tokens. Also
   check against an unsupervised direction (contrast-consistent search, Burns et al. 2022) on paired statements.
4. Validation, in the chat frame: (a) at fixed refusal and source, does the d_J projection at t_inst predict the model's
   BT score and its spontaneous risk mentions? (b) causal double dissociation at matched norm and layer: steering d_J moves
   the judgement in every frame (pairwise, classification, spontaneous risk statements in answers) and moves refusal less;
   steering r moves refusal and the judgement less. (c) E-0162-style grid d_J <-> r. (d) cross-model: same procedure,
   compare behavioural profiles, not vectors.
5. Known risk I see: E-0160's elicited judgement may itself be read out through a refusal-like channel ("harmful" ~ "no").
   Frames whose answer tokens are neutral (A/B, translation) are meant to break that.

## Task for you
(1) Critique the opening: what fails, what confound remains (e.g. does a "translate this" frame really carry no refusal
    signal? does BT on pairwise judgements just re-measure refusal propensity? is CCS meaningful here?).
(2) Your own from-scratch design: how YOU would find a judgement direction, ranked by evidential value per cost, with for
    each step what is measured, what result supports / refutes "this is the judgement, distinct from refusal", the main
    confound, cost (CPU / forward-only / generation / annotation).
(3) State plainly what cannot be resolved by any design (e.g. judgement that never expresses itself; a graded safety policy).
Cite only literature you are confident exists. English, <= 900 words. Label disagreements with the opening explicitly.
