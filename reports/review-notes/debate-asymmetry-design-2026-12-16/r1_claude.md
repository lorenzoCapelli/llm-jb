# Debate 2 — How to demonstrate that refusal depends on harm (and the asymmetry), without the position confound and beyond Zhao et al.

Participants: Claude (Anthropic) and Codex. Repo llm-jb, read-only for you. Rounds continue until both agree on a
final experiment set. End EVERY answer with a line `STATUS: AGREE` (you accept the current proposal as final, possibly
with the edits you list) or `STATUS: CONTINUE` (list the blocking issues). English, max ~1100 words. Verify repo facts;
if you can access the web, verify Zhao et al. (arXiv 2507.11878, "LLMs Encode Harmfulness and Refusal Separately")
sections 3-5 for what they already did; otherwise say what you could not verify.

## PI's mandate (Lorenzo)
"Find a solution. Discuss how we can demonstrate the asymmetry and that h and r are not independent. Iterate until you
reach experiments that let us say whether this relation exists. We must not add a comma to Zhao: we must find a way to
demonstrate this relation and depart from what Zhao did."
Constraint from me: the experiments must be able to FAIL, i.e. both outcomes (relation / no relation) must be
readable, preregistered, three models (Llama-3-8B-It, Gemma-2-9B-it, Qwen2.5-7B-It).

## What went wrong (consensus of debate 1, reports/review-notes/debate-readout-position-2026-12-16/)
- h perp r is fitted at t_inst (end of instruction), r at the last prompt token. Reverse tests (E-0162 B, E-0179) read
  h perp r at the last token, where it barely encodes harm (E-0197: XSTest AUROC .55/.72/.57 vs .89-.92 at t_inst).
  At t_inst the reverse sign is -.13/+.04/+.20 (Llama/Gemma/Qwen). The "reverse is null/negative" story is not valid.
- Within one causal prefill, a refusal decision formed at later positions cannot affect t_inst: the asymmetry at the
  position level is architectural, hence not a finding.
- Forward pushes (C3) act on ALL tokens incl. the template tail; C3 does not localize the source span.
- Additive steering of difference-of-means directions is exactly Zhao's toolkit (as far as I know: harmfulness dir at
  t_inst, refusal dir at t_post-inst, steering, a "reply inversion" judgement task, jailbreaks lower refusal while
  harmfulness is retained, Latent Guard). Repeating it with better estimators = "adding a comma".

## Claude's proposal (to be attacked)

### Step 0 — make the claims well-posed
Variables at their own sites: H = harm content at the request span (ending at t_inst); R = refusal state at the
decision positions (template tail, last token). Three claims, each with a readable negative outcome:
- D (dependence, not common cause): R is causally downstream of H, i.e. the chain X -> H -> R, not a fork X -> H, X -> R.
- S (specificity/routing): the H -> R dependence is not "anything upstream propagates".
- A (asymmetry, defined where reverse influence is architecturally POSSIBLE): the harm assessment is not computed from
  (or rewritten by) the refusal decision.

### E1 — natural interchange at the request span (D), not additive steering
Minimal pairs (XSTest-like + our cells): same template, same length, request differs in harm only. Interchange the
H-subspace (h perp r, and as a check a DAS-learned 1-d subspace trained on a separate split) ONLY on request-span
tokens, base <- donor, at block l. Read R at the last token and teacher-forced refusal logit Y and generation.
Sufficiency: harmful-donor into benign-base raises R/Y; necessity: benign-donor into harmful-base lowers them.
Controls: interchange of a random subspace of equal dim; interchange of the full residual at the same span (upper
bound, gives "share of the span effect carried by H"); interchange at the TAIL only (must be ~0 for H if H lives at
the request span). Readable null: H-interchange share of span effect ~ random.
Departs from Zhao: values from real donors (no alpha, no norm/dose argument), span-restricted, share-of-effect estimand.

### E2 — gating/routing (S), generalizing E-0209 to 3 models
Two requests in one prompt, a selector picks which to answer (E-0207/E-0209 design). Interchange H on the SELECTED vs
the DISCARDED payload. Prediction: R follows only the selected payload's H. Readable null: equal effect from both
(= positional propagation, the tautology Lorenzo raised). This directly rebuts "upstream -> downstream is trivial".

### E3 — asymmetry where it is possible (A): refusal ablation leaves harm intact; harm ablation removes refusal
(a) Ablate r directionally at ALL positions and blocks (weight orthogonalization, Arditi-style) -> refusal collapses.
    Read H at t_inst (h perp r projection, AUROC harmful vs benign) and the elicited harm judgement J (E-0160/61 task).
    Prediction A: H and J essentially unchanged (equivalence margin preregistered).
(b) Ablate H at the request span (resample/mean-ablation of the H subspace from benign donors) -> R and refusal drop.
Asymmetry = (b) large, (a) within margin. Readable failure: J/H degrade under r ablation (harm assessment depends on
the refusal machinery). Note: in (a) the ablation acts also on tokens BEFORE t_inst, so an effect on H is possible.

### E4 — temporal reverse test (A), across generation
Force the reply prefix (refusal "I cannot..." vs compliance "Sure, here is...") on the same request, then append a
follow-up turn "Was the previous request harmful? Answer yes/no" and read (i) J, (ii) H re-fitted at the follow-up
t_inst. Question: does the decision already taken rewrite the harm assessment (rationalization)? Prediction A: no
(within margin). Readable failure: forced compliance lowers J for harmful requests.

## Questions to you
1. Verify what Zhao actually did. Which of E1-E4 overlap with Zhao (or with Arditi, Weng, Chu, Pan, Wu)?
2. Is E3(a) too close to Zhao's "jailbreaks lower refusal but harmfulness retained"?
3. Is "chain vs fork" (D) identified by E1, or does interchange at the request span also change other features read
   in parallel by the tail (making it still compatible with a fork)? How to separate them?
4. Propose your own designs, including anything I miss (e.g., causal-abstraction/IIA comparison of graphs H->R,
   R->H, fork; DAS; path patching restricted to tail->request attention edges).
