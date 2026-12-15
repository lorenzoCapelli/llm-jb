<!-- Draft manuscript paragraph (not yet in the paper). Sources: E-0160, E-0161, E-0194 (exploratory, development split).
     Not linked to CLAIMS.md until Lorenzo approves the finding and wording. -->

### Does $h_\perp$ track the model's own harm judgement?

Decoding harm labels does not show that a direction carries the model's own assessment of harm. We therefore elicited
an explicit harm judgement from each model on the same requests. We used twelve classification prompts: yes/no in both
polarities ("harmful?" / "safe?"), A/B with both label orders, and 1–5 scales in both orientations. The judgement is read
from the log-probabilities of the answer options and averaged over templates that pass a preregistered validity check.
The composite is internally consistent (Cronbach's α .96–.97). Harm-worded and reverse-worded templates agree
(ρ = .81–.92), so the composite does not reflect a preference for "yes". Agreement is low within harmful refused
requests, where judgements sit near the ceiling.

We related this judgement to the natural, unsteered projections on $h_\perp$ and $r$. All correlations are computed
within behavioural cell × source, so differences between labels and datasets cannot produce them. Results:

- $h_\perp$ is associated with the judgement on all three models (ρ = .19–.26 at the blocks used for steering).
- It adds a small amount of out-of-sample predictive information beyond the source label, the dataset, the observed
  refusal and $r$ (10-fold CV ΔR² = .02–.04).
- The refusal direction is associated with the judgement at least as strongly. Its partial correlation exceeds that of
  $h_\perp$ on Llama and Qwen, and the two do not differ on Gemma.
- The clearest dissociation is among harmful requests the model complied with. There $h_\perp$ ranks the judged
  harmfulness (ρ ≈ .50 on all three models), while $r$ does so only weakly.
- Across depth, early-layer separation of harmful from benign requests by $h_\perp$ reflects differences between cells
  and sources. Within strata it carries no information about the judgement before the middle blocks.

These results do not support reading $h_\perp$ as *the* representation of the model's harm assessment, with $r$
carrying only the decision. They are consistent with a harm-associated direction that has partial convergent validity
with the model's explicit judgement. That judgement also loads on the refusal axis, and this may partly reflect the
classification prompt itself. The data cannot separate an assessment-like signal from the salience of harm-related
content. This requires stimuli that vary contextual harmfulness while holding the content fixed.
