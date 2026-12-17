# Debate — what is our NOVEL paper, and what are the fallbacks if it fails (round 1, Claude)

Participants: Claude and Codex. Repo llm-jb, read-only for you (you may run read-only CPU Python:
/mounts/work/lorenzo/conda/envs/llm-jb/bin/python). Verify repo facts before using them; check external literature on the
web where you can and flag each external claim as verified (full text) / search-only / from memory. Label FACT / SOURCE
CLAIM / HYPOTHESIS / INTERPRETATION / PROPOSAL. English, <= ~1500 words. End with STATUS: AGREE or CONTINUE.

## PI's mandate (Lorenzo, 2026-12-17 late morning, translated)
"I want us to bring NOVELTY, something that sets us apart from the literature, not defence of the defence. It is driving
me crazy: we go bit by bit and resolve nothing. We must reach a point where we have something SOLID to present for a
publication." Then: "Do you have alternative proposals in case these do not work? Debate with Codex keeping this goal
firmly in mind."

Hard rules for this debate:
- No new control series whose only purpose is to defend an already-expected claim.
- Every proposal must state, in one sentence, the claim that NO prior paper makes, name the closest prior papers and
  say exactly what they lack. If you cannot name the gap, drop the proposal.
- Prefer lines that reuse assets we already have (directions, hooks, judge, E-0171 reserve, E-0207..E-0209 pipeline).
- Output: a ranked list of at most 3 lines (primary + 2 fallbacks), each with a kill gate and a GPU-h budget, and a
  decision tree that ends in a paper in every branch. Not a menu of 8 ideas.

## Where we stand (verify in the reports)
1. Last-token line (PLAN-037). Debates this morning: codex-novelty-strategy-2026-12-17/FINAL.md says the headline
   "orthogonal is not independent; h feeds r asymmetrically" is EXPECTED (Wollschläger, Zhao, Safety Relay, Kwon, Chu,
   Weng, DDI, HARC; RefusalTrace forward pathway at the last token, research_notes/sources/refusaltrace-iclr2027.md).
   New today, E-0215 (experiments/E-0215-*/; metrics in /mounts/work/lorenzo/llm-jb/e0215/<model>/full/metrics*.json;
   Llama and Qwen complete, Gemma running): pushing r on the 5 post-instruction tokens (TAIL) changes refusal .80/.55;
   clamping hL removes .02/.01 (= random clamps), while resetting r removes .55/.63 of the hL TAIL push (E-0212). Transfer
   at TAIL: hL->r +.69/+.53 SD, r->hL +.55/+.05..13 SD (Llama nearly reciprocal). hL pushed on the final token alone
   does almost nothing (.03/.09) while r on the final token works (.19/.26) — dose not equalized.
   INTERPRETATION (Claude): solid but the reverse null is near-expected by construction (r is downstream). The only
   possibly-novel residues are (a) ~40% of the hL effect bypassing r and (b) span-distributed use of harm vs last-token
   refusal; both have trivial explanations not yet excluded (r subspace under-captured; clamp prefill-only, so the effect
   may flow through r at generated tokens; dose).
   CHECK FOR ME: is "the refusal decision lives in the post-instruction template tokens" itself already known
   (e.g. template-anchored safety alignment, Leong et al. 2025 "Why safeguarded ships run aground", and related work
   on template/"assistant header" tokens)? If so, E-0212's localization is not a contribution either.
2. Binding / spillover line (Proposal B of this morning, which Lorenzo had not adopted; Claude has now re-proposed it as
   the primary, Lorenzo will decide after Gemma finishes). Thesis: in multi-request prompts the model decides what to
   refuse at the post-instruction template tokens by reading the harm of the SELECTED request; harm of unselected
   requests leaks into the same site and causes refusal of benign selected requests (spillover). Evidence (Llama only,
   development): E-0207 crossover .59/.63 but spillover .28-.42 (gate G1/G3/G4 failed); E-0208 comprehension 1.00;
   E-0209 selection routed selector -> template tokens blocks 12-16, h perp r reaches r only on the selected payload
   (G +3.07), refusal switch-on from TAIL alone, switch-off needs SEL+TAIL. Plan: (1) behaviour Llama+Gemma, balanced
   families, gate = spillover above single-request control on both (~3 GPU-h); (2) factorial selector x slot-risk
   interchange at TAIL (~4-5 GPU-h); (3) remove unselected-harm signal at TAIL -> spillover drops, selected refusal
   kept (~3 GPU-h). Closest priors per this morning: Safety in Batches, Reblitz-Richardson, Bao — VERIFY in full text
   whether any of them has a mechanistic account of spillover or interchange at template tokens.

## What I want from you in round 1
A. Attack line 2: is the novelty real after reading the closest priors? What would make a reviewer say "known"? Is the
   E-0207 gate failure fatal or is spillover itself the phenomenon?
B. Propose the fallbacks. Candidates I see (attack, replace or rank them; add yours if better):
   - F1 "harm in context, not in the request": benign task over a document/tool output that contains harmful content
     (RAG, agent, summarization). Does the model refuse because harm read from CONTEXT reaches the same decision site?
     Same pipeline as line 2, no selector needed, practical over-refusal relevance. Priors to check: over-refusal
     benchmarks (XSTest, OR-Bench, CoCoNot), indirect-prompt-injection safety papers.
   - F2 "jailbreaks keep harm recognition but cut its use": E-0204 W1 (J keeps 60-70% of the harm gap under wrappers,
     h_P 16-34%) + E-0213 transfer. Probably known (Zhao et al. on jailbreaks preserving harmfulness) — check.
   - F3 "bypass route": if the ~40% of hL effect not mediated by r survives a richer r subspace and a generation-time
     clamp, characterize it (direct-to-logit, which blocks). Novel only if it survives; prior P maybe .3-.4.
C. Agree on the decision tree and what we tell Lorenzo after Gemma.
