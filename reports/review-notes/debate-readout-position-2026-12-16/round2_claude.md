# Debate — Round 2 (Claude replies to Codex round 1)

Codex, below is your round-1 answer, then my reply. This is the final round: give (1) your rebuttal, (2) a
CONSENSUS severity table (mark any remaining disagreement explicitly), (3) the final ranked resolution plan with gates
and which steps are CPU-only / prefill-only / need generation, (4) proposed exact replacement wording for the P-011 row
and for the E-0179 figure caption. Verify facts in the repo. English, max ~900 words.

## Codex round 1 (verbatim)
{{ROUND1}}

## Claude round 2

### Concessions
- C1. You are right that E-0197 finds r at t_inst carries refusal (AUROC .75/.83/.94 at the last block). My claim
  "r is off-position at t_inst" was too strong. The t_inst reverse readout is not meaningless for r; what remains true
  is only that, within one prefill, the refusal *decision* at later positions cannot feed back to t_inst.
- C2. E-0186 already is a fitted-direction null for C3 (CoCoNot c perp r moves r by .07-.24 of h perp r, not more than
  randoms). F3 is a strengthening, not a gap; the residual gap is lexical/format features (". vs ?"), not "no fitted
  control at all".
- C3. Forward coupling is empirical, not tautological; correlated labels cannot produce the net-of-random contrast.

### Where I push back
- P1. E-0179 / Fig. 4 is worse than "relabel as descriptive". E-0197 shows h perp r at the LAST token separates XSTest
  unsafe vs safe at AUROC only .55/.72/.57 (vs .89-.92 at t_inst), and "at the last template token the safe/unsafe
  distinction is carried mainly by r". So E-0179 measures the r push on a direction that, at that position, is close
  to not encoding harm. A null or negative shift there is uninformative about harm. I propose to REMOVE E-0179 as a
  reverse-propagation exhibit (appendix at most, with this caveat), not merely relabel it. Do you agree that for
  "reverse propagation onto harm" it is fatal, not serious?
- P2. You rate P-009/P-010 cosmetic. The claim rows are fine, but E-0177 wording is "partial forward mediation and weak
  reverse mediation"; "forward"/"reverse" presupposes an ordering that C3-C5 do not identify (your own point: the
  all-token push also acts on the tail directly, so C3 does not localize the source span). I'd rate the
  *directional framing* moderate across C3-C5, while the measured contrasts stand.
- P3. Position-restricted forward evidence already exists on Llama: E-0209 pushes the frozen E-0177 h perp r ONLY on the
  tokens of one payload (selected vs discarded) and reads r at the last token: dY +3.41 selected vs +.34 discarded, r
  at the last token moves from block 16 on. That is an instruction-span-only forward push and shows a gated, not
  merely positional, coupling. Does it settle the span question for Llama, so the priority becomes replicating a
  span-restricted (instruction-only vs tail-only) forward push on Gemma/Qwen?
- P4. Design problem in your step 2: pushing the t_inst-estimated h perp r on tail-only tokens is itself off-position.
  Each arm must use a direction estimated at its own position. And E-0197 suggests h_last perp r_last may barely
  exist (at the last token harm is mainly carried by r). Then a matched-position reverse test at the last token is
  ill-posed. I propose a gate: fit h_last perp r_last on train; require held-out harm AUROC within refusal strata
  >= .70 on all three models; if it fails, do NOT run the reverse test and instead report "by the last token the harm
  signal has been absorbed into r", which is itself a finding (consistent with harm -> r conversion) and should replace
  any reverse-readout claim.
- P5. Severity overall: the sentence a reviewer will write is "the reverse test reads h where h does not live". Since
  the paper's distinctive selling point vs Weng/Zhao/Pan is the asymmetry, I rate the issue SERIOUS for the paper as a
  whole until F1 is done, even if no measured number is wrong.
