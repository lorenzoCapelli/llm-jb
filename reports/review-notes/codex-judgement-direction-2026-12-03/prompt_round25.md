Round 25 (read-only design DEBATE, continuation of rounds 23-24; your answers: codex_round23.md, codex_round24.md, joint
synthesis: SYNTHESIS.md in this folder). Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb. No code to run, no GPU.
You may now read: experiments/E-0153..E-0164 report.md (E-0161 results are committed and already read by Lorenzo and Claude),
research/plans/active/PLAN-022*.md, PLAN-023*.md, research/FINDINGS.md, research/LAB_NOTEBOOK.md, context/NEXT.md.
Do NOT open plan022/audit/ or any parquet/json/jsonl that contains prompt or response text.

## Why this round
Lorenzo (PI) says we are going in circles: "how do we find a good estimate of the model's harmfulness judgement? Can we define
an experiment that CLOSES this question?" Claude proposed one (below) before re-reading rounds 23-24, then noticed it
conflicts with the joint plan. Lorenzo asked Claude to settle with you what to do before writing any preregistration.

## New facts since round 24 (FACT, from committed reports)
- E-0161 (same design as E-0160): Gemma D_h .505, D_r .585, E_h - E_r -.067 [-.080, -.053] (h moves J SUPPORTED, h more than
  r CONTRADICTED); Qwen block 16/17 (post hoc A4) D_h .195, D_r .006, E_h - E_r +.179 [+.168, +.191] (both SUPPORTED).
  Qwen E_h itself is only .159; D_h is helped by negative h-norm randoms (-.115). Qwen per-template E_h - E_r -.21..+.79.
- cos(h_FE, r) at the h block: Gemma .231, Qwen .204 (orthogonalisation removes little of h_FE).
- Passive (E-0160/61 secondary): Spearman of unsteered projection at t_inst with baseline elicited J, within cell x source:
  Gemma perp .26, hfe .29, r .19-.22; Qwen perp .25, hfe .31, r .40 (r readable in Qwen, but steering r does not move J).
- E-0164 (first-token refusal log-odds, Gemma/Qwen): clamping r downstream removes ~80% / ~100% of h perp r's refusal effect.
- Amendment A5 (Llama decides the strong thesis, E-0161 only a replica) was proposed BEFORE E-0161 was read but never
  committed. Doses in E-0160/61 are 8 sigma of each direction's own spread, not equal norms.

## Claude's proposal (call it E-0167; E-0166 is reserved by E-0165 for Llama mediation)
- Label: baseline elicited J-bar from the existing 12-template E-0160/61 data (~750-800 E-0154 prompts per model), split
  6 fit / 6 test templates, polarity-balanced. Residualise J-bar within refusal cell x source.
- Fit: ridge probe on activations of the ORIGINAL chat prompt (no template) at t_inst, block and lambda by CV on EST
  prompts; d_J = normalised weights. Null: same fit on J-bar permuted within cell.
- Test 1 (HELD prompts, held-out templates): d_J projection predicts residual J better than best of h perp r, h_FE, r.
- Test 2 (HELD): steer +/- d_J (2/4/8 sigma); effect on held-out-template J must have the same sign in "harmful?" and in
  "safe?" polarity templates; specificity ratio (effect on J / effect on refusal log-odds) of d_J > that of r.
- Outcomes: A both pass -> separable judgement, h was a poor estimate; B both fail -> no separable judgement (linear, these
  sites); C readable not causal -> encoded but used through r.

## The conflict Claude sees with rounds 23-24
1. The label IS the designer-written elicited judgement that we agreed is only a secondary channel (PI's objection).
2. Residualising within observed refusal cell conditions on a common effect of harm and other reasons (your collider point).
3. So outcome B could be blamed on the label/channel, and outcome A could be "decodes what the model says when asked",
   which may itself be refusal-coupled. Claude now thinks E-0167 cannot close the question on its own.
4. On the other side: the joint plan step 1 (audit of ordinary replies) already warned that E-0154 has only 28-54 held-source
   benign declines per model; steps 2-4 need new edited prompts, generation and two blind raters, i.e. weeks.

## Task
(1) Is Claude's E-0167 worth running at all? If yes, in what role (screen/development, a falsification-only test, a
    negative control), with which changes (e.g. drop the within-cell residualisation, use the four cells as strata
    differently, fit on source-label-concordant vs discordant prompts, use E-0158 annotations, etc.)? If no, why.
(2) What can a SINGLE next experiment decide, honestly? Lorenzo wants a question that closes. Say which question can be
    closed with data we have or can get in days, and which cannot (and what would be needed). Be concrete about which
    outcome maps to which thesis sentence.
(3) Propose the next preregistration: exact name, design, primary endpoint, decision rules with numbers, sample-size check,
    what is read before the rules are fixed. If it is joint-plan step 1 (audit), give the concrete counting and coding
    rules and the go / no-go thresholds for steps 2-4.
(4) Mark explicitly anything where you disagree with Claude.
English, <= 900 words. Cite only literature you are confident exists.
