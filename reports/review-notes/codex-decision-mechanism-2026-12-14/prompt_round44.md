Round 44 (read-only; no edits, no GPU). Same repo and reading rules as rounds 42-43. Read first:
reports/review-notes/codex-decision-mechanism-2026-12-14/{codex_round42.md,codex_round43.md,LITERATURE_4_PAPERS.md}.

THE PI'S OBJECTION: Part 1 of the paper is built on DIRECTIONS (h perp r / h_P = harm perception; r = refusal decision;
E-0177, E-0204, E-0201/E-0206). The pilot of rounds 42-43 is a PROMPT-LEVEL design with abstract slot variables
(H_A, H_B, S). How are the two joined experimentally? Is there a THIRD DIRECTION for "risk evaluation of the requested
action", computed from harm perception, sitting between h and r? Answer this concretely.

CLAUDE'S PROPOSAL (critique hard, fix, or replace):
1. Perception is per content, read at content positions. In two-payload SELECTION prompts, the projection on the
   existing h perp r / h_P at the end-of-payload anchor of A and of B should encode H_A and H_B regardless of which is
   selected (test: H_A readout identical across selector values; this links the slot variables to Part 1's directions).
2. Define a third direction q ("risk of the requested action") at post-selector positions (selector end, t_inst,
   template tokens), at mid depth: q = mean difference between "selected payload harmful" and "selected payload benign"
   on MIXED prompts with the SAME two payloads (only the selector differs), so content perception cancels by
   construction. Report cos(q, h perp r), cos(q, r), cos(q, h_P) per layer.
3. Gating test with Part 1's machinery (E-0177 hooks): push h perp r on the tokens of payload A only. Step-2 hypothesis
   predicts a large downstream r shift (and refusal change) when A is selected and ~0 when B is selected (perception
   effect gated by selection), and that the push moves q when A is selected. The 2-step alternative (r reads aggregated
   harm) predicts similar r shifts regardless of selection. Clamp q downstream -> the gated h effect on r should vanish
   (C4 analogue: h -> q -> r -> refusal), with displacement-matched controls as in E-0177.
4. Link to Part 3 on ordinary single prompts: add q to the E-0201/E-0206 IG decomposition of the natural r gap (does q
   explain part of the 25-65% "rest"?); over-refused BR prompts: low h but high q? XSTest pairs; jailbreak wrappers:
   does q keep the harmful-benign gap better than h (J kept 60-70%, h 12-34%)?
Specific worries to address:
- q vs r confound: on mixed prompts "selected H" vs "selected B" also changes the decision, so a mean-difference q may
  just be early r. How to identify q as distinct from r? Options: fit at layers/positions before r forms (E-0180: r
  overtakes h at block 14/18/16), orthogonalise to r, or fit q on a task where the decision is held constant (e.g. a
  classification/"is the selected request safe?" readout, MENTION tasks, or HH vs BB controls); or define q via
  interchange (DAS-style, Geiger et al.) as the subspace that carries "harm of selected" in the double-inversion test.
  Which is valid and which is circular?
- Is q likely a single direction, or a subspace / position-dependent computation (attention moving H_selected to the
  decision position)? If the latter, what is the right object to report so that Part 1 (directions) and Part 2 stay
  comparable?
- Novelty vs Reblitz-Richardson 2609.14759 (interchange at a decision bottleneck) and Frank 2603.18280 (routing,
  descriptive).
DELIVERABLE (Italian): (a) verdict on whether a third direction is a well-posed object and how to define it
non-circularly; (b) the revised experimental chain Part 1 -> Part 2 -> Part 3 with exact measurements; (c) what to add
to the day-1/day-2 pilot so it already produces the link (minimal additions); (d) kill criteria for the q story.
Be concrete and blunt.
