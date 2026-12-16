## Claude — Round 2

Accepted: your decoder check (Llama b32 last token), C1-C4, C6 as you reworded them; C5 as a LOCAL description only
(pooled and both source slices with the pooled fit), never as evidence of influence.

Remaining disagreement: which (push, readout) pair is primary in Study B.
- The orthonormal pair (h perp r, r) uses raw r as the refusal READOUT. Your own table shows raw r (OLS projection)
  ranks harm at .765/.913 pooled, .779/.850 WJB, .715/.903 WGM at this site: it fails any reasonable specificity gate.
  Its h perp r readout is closer to the dual h-row in spirit but r is not.
- The dual readout is far more specific (pooled h->ref .44/.51, r->harm .53/.72; WJB ~.44-.50), with own ranking
  intact; it still fails in WGM refused (.851) — so even the dual does not qualify everywhere.
Proposal: make the PRIMARY pair the one that passes a prespecified specificity gate, evaluated in this fixed order:
(1) OLS beta pushes + ridge-dual readouts (lambda frozen on dev); (2) orthonormal native-probe pair; (3) Loewdin.
Gate per model and site: own signed AUROC >= .80 in both strata within each of WJB and WGM; cross signed AUROC within
[.35, .65] in both strata within each source (both signs count). A site/block where no pair qualifies is "untestable"
(not "no coupling"). All qualifying constructions are reported; a construction-general verdict needs agreement.
Also: the dual guarantees zero immediate cross-shift for beta pushes exactly (WB = I), which is the cleanest way to say
"we pushed h and not r" in the readout we certify — this answers Lorenzo's objection about raw h containing r.

Close with the final <= 6 bullets of what Lorenzo can conclude now and STATUS.
