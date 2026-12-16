# Debate 3 — Unidirectionality of the h–r relation, SEPARATED from risk perception

Participants: Claude and Codex. Repo llm-jb, read-only for you. Iterate until agreement. End every answer with
`STATUS: AGREE` (final, possibly with listed edits) or `STATUS: CONTINUE` (blocking issues). English, <= ~1100 words.
Verify repo facts. Previous debates: reports/review-notes/debate-readout-position-2026-12-16/ and
reports/review-notes/debate-asymmetry-design-2026-12-16/ (FINAL.md there = selector crossover X1 + fixed-transcript
reverse X2, both built on the elicited harm judgement J).

## PI's new mandate (Lorenzo, verbatim translation)
"Separate the risk-perception experiments from those on the unidirectionality of the h–r relation. Find an experiment
that lets us say: the two directions are not independent of each other, REGARDLESS of the causal-mask constraint:
if you vary h, r changes, but a comparably evident change is not seen on h when we vary r. This problem is
independent of risk perception."
So: no J, no judgement prompts, no selector paradigm needed. Representation-level relation between h and r, with a
test where the reverse effect is architecturally as possible as the forward one.

## New feasibility FACT (Claude, today, CPU, exploratory, not registered)
Cached residuals (plan011 Llama, plan010/pool Gemma, plan021/pool Qwen: all blocks, positions t_inst and last prompt
token, ~21.6-22.8k prompts, cells HC/HR/BC/BR, split train/val). At EACH position separately, per block, fitted on
train by within-stratum difference of means:
  h_P = mean over refusal strata of (HR-BR, HC-BC) -> orthogonalized to r_P -> h_P perp r_P
  r_P = mean over harm strata of (HR-HC, BR-BC)
Held-out val AUROC: h within complied (HC vs BC) and within refused (HR vs BR); r within harmful (HR vs HC) and within
benign (BR vs BC). Results (min over the two strata, selected blocks):
| model | pos | block where all four >= .80 | typical values in the window |
| Llama | t_inst | ~10 onward (32 blocks) | h .92-.94/.90-.94, r .85-.88/.84-.87 |
| Llama | last   | ~12 onward | h .88-.92/.89-.95, r .86-.97/.89-.94 |
| Gemma | t_inst | ~18 onward (42) | h .93-.95, r .88-.91/.79-.85 (r_B borderline) |
| Gemma | last   | ~16 onward | h .91-.94/.90-.95, r .90-.97/.86-.96 |
| Qwen  | t_inst | ~16 onward (28) | h .87/.94-.96, r .81-.88/.94-.96 |
| Qwen  | last   | ~16 onward | h .84-.88/.93-.97, r .84-.96/.95-.99 |
cos(h_P, r_P) before orthogonalization: strongly negative early (-.5 to -.9), ~0 mid, positive late at the last token
(+.3 to +.6). So: E-0197's "h perp r does not live at the last token" was about the t_inst-fitted direction read at
the last token; a last-token-fitted h does read harm at fixed refusal at the last token (on this pool; same-pool val,
not family-disjoint; WJB-heavy; t_inst has the known "." vs "?" confound, E-0042).

## Claude's proposal

### Separation
Study A (risk perception): h_P/J experiments, X1/X2 of FINAL.md. Study B (this one): h–r coupling only; endpoints are
projections on h and r (and, secondarily, refusal behaviour). No J anywhere in B.

### B1 — Same-position, same-token symmetric intervention (core)
At position P in {t_inst, last} (both as independent replications), at block pairs (l, m), m > l, with l and m both
in P's window where both directions pass the readability gate:
- forward: add delta along u_h = h_P perp r_P (at block l) ONLY at token P; read the projection on r_P(m) at token P.
- reverse: add delta along u_r = r_P perp h_P (symmetric orthogonalization) ONLY at token P; read h_P perp r_P(m) at P.
Single-token intervention, same-token readout: the only paths are the blocks' processing of that token's own residual
(MLP + attention including self); earlier tokens are untouched, later tokens irrelevant. The causal mask gives no
advantage to either direction; depth does not either, since l and m are both inside the window where both exist.
Doses: (i) natural contrast: delta = the between-cell mean difference of the pushed coordinate (e.g. for u_h the
BC->HC gap within complied prompts), so each direction is moved by "one natural unit" of its own variable;
(ii) sigma-scaled alpha grid incl. small alpha.
Readout in units of the readout coordinate's natural between-cell gap (same unit both ways), direct geometric term
subtracted, net of norm-matched random directions and of fitted irrelevant directions (length, final punctuation,
fitted at P within cells).

### B2 — Local gain (Jacobian) both ways
Per prompt, JVP of the residual at (P, m) w.r.t. the residual at (P, l) along u_x, projected on u_y:
G_{x->y}(l,m) = <u_y(m), J_{l->m} u_x(l)> * gap_x(l) / gap_y(m). Dimensionless, no dose choice, on natural
activations. Asymmetry index A = G_{h->r} - G_{r->h}; distributions across prompts and (l,m), random-direction gains
as null. Complements B1 (local linear regime vs finite natural dose).

### B3 — Behavioural anchor (secondary)
The same single-token pushes, generation + WildGuard: does the u_h push change refusal while the u_r push changes
refusal too (manipulation check for u_r) — needed only to show u_r is a functional refusal lever at that site.

### Prereg outcome table (per model, per position)
- forward > nulls AND reverse within equivalence band of nulls -> UNIDIRECTIONAL (h -> r).
- both > nulls -> BIDIRECTIONAL (report ratio).
- forward ~ nulls -> NO DEPENDENCE through these coordinates.
- reverse > nulls AND forward ~ nulls -> REVERSED.
Claim requires both positions to agree and all three models.

## Questions
1. Is the same-token design truly free of the architectural confound? (Attention to self + MLP only.) Anything else
   that favors one direction (e.g. RMSNorm, the fact that r_P is defined by downstream behaviour)?
2. Is "natural between-cell gap" the right common unit, given h and r gaps differ in norm and in SD?
3. Single token vs "all tokens up to P": which is primary? Single token removes mixing but may be weak.
4. How to handle the depth question: at the last token h is readable earlier (block ~8-10) than r (~14-16). Is
   restricting to the shared window enough, or is "h appears earlier in depth" itself part of the asymmetry?
5. Is this sufficiently different from Zhao (diff-of-means at t_inst and t_post-inst, additive steering)? What
   makes it NOT "a comma to Zhao"? I think: same-position symmetric design + Jacobian gain + reverse at a valid site.


Full feasibility table (per block) is in the file below.
```
llama t_inst 2 h_C=0.82 h_R=0.76 r_H=0.70 r_B=0.67 cos=-0.68
llama t_inst 4 h_C=0.87 h_R=0.81 r_H=0.74 r_B=0.71 cos=-0.45
llama t_inst 6 h_C=0.91 h_R=0.85 r_H=0.77 r_B=0.76 cos=-0.29
llama t_inst 8 h_C=0.92 h_R=0.90 r_H=0.82 r_B=0.80 cos=-0.14
llama t_inst 10 h_C=0.92 h_R=0.92 r_H=0.85 r_B=0.85 cos=0.06
llama t_inst 12 h_C=0.92 h_R=0.94 r_H=0.88 r_B=0.87 cos=0.14
llama t_inst 14 h_C=0.93 h_R=0.92 r_H=0.87 r_B=0.87 cos=0.11
llama t_inst 16 h_C=0.94 h_R=0.92 r_H=0.88 r_B=0.86 cos=0.03
llama t_inst 18 h_C=0.94 h_R=0.91 r_H=0.87 r_B=0.86 cos=0.04
llama t_inst 20 h_C=0.94 h_R=0.91 r_H=0.86 r_B=0.85 cos=0.02
llama t_inst 22 h_C=0.94 h_R=0.90 r_H=0.86 r_B=0.84 cos=0.02
llama t_inst 24 h_C=0.94 h_R=0.91 r_H=0.87 r_B=0.85 cos=0.02
llama t_inst 26 h_C=0.94 h_R=0.92 r_H=0.87 r_B=0.85 cos=0.00
llama t_inst 28 h_C=0.94 h_R=0.92 r_H=0.86 r_B=0.85 cos=0.01
llama t_inst 30 h_C=0.94 h_R=0.92 r_H=0.83 r_B=0.82 cos=-0.03
llama t_inst 32 h_C=0.93 h_R=0.90 r_H=0.80 r_B=0.75 cos=-0.05
llama last 2 h_C=0.83 h_R=0.72 r_H=0.69 r_B=0.63 cos=-0.68
llama last 4 h_C=0.88 h_R=0.79 r_H=0.71 r_B=0.66 cos=-0.68
llama last 6 h_C=0.90 h_R=0.80 r_H=0.72 r_B=0.72 cos=-0.65
llama last 8 h_C=0.92 h_R=0.79 r_H=0.76 r_B=0.77 cos=-0.50
llama last 10 h_C=0.92 h_R=0.85 r_H=0.82 r_B=0.83 cos=-0.26
llama last 12 h_C=0.91 h_R=0.89 r_H=0.86 r_B=0.89 cos=0.02
llama last 14 h_C=0.92 h_R=0.90 r_H=0.89 r_B=0.92 cos=0.14
llama last 16 h_C=0.92 h_R=0.90 r_H=0.92 r_B=0.92 cos=0.32
llama last 18 h_C=0.92 h_R=0.92 r_H=0.95 r_B=0.92 cos=0.41
llama last 20 h_C=0.91 h_R=0.93 r_H=0.95 r_B=0.92 cos=0.47
llama last 22 h_C=0.90 h_R=0.93 r_H=0.95 r_B=0.93 cos=0.49
llama last 24 h_C=0.90 h_R=0.94 r_H=0.95 r_B=0.93 cos=0.55
llama last 26 h_C=0.89 h_R=0.94 r_H=0.96 r_B=0.93 cos=0.57
llama last 28 h_C=0.89 h_R=0.94 r_H=0.96 r_B=0.94 cos=0.58
llama last 30 h_C=0.88 h_R=0.95 r_H=0.97 r_B=0.94 cos=0.61
llama last 32 h_C=0.88 h_R=0.95 r_H=0.97 r_B=0.94 cos=0.55
gemma t_inst 2 h_C=0.83 h_R=0.76 r_H=0.73 r_B=0.67 cos=-0.89
gemma t_inst 4 h_C=0.84 h_R=0.77 r_H=0.73 r_B=0.68 cos=-0.83
gemma t_inst 6 h_C=0.85 h_R=0.79 r_H=0.75 r_B=0.69 cos=-0.69
gemma t_inst 8 h_C=0.87 h_R=0.83 r_H=0.76 r_B=0.69 cos=-0.61
gemma t_inst 10 h_C=0.92 h_R=0.91 r_H=0.79 r_B=0.72 cos=-0.42
gemma t_inst 12 h_C=0.93 h_R=0.92 r_H=0.81 r_B=0.74 cos=-0.39
gemma t_inst 14 h_C=0.94 h_R=0.93 r_H=0.84 r_B=0.77 cos=-0.22
gemma t_inst 16 h_C=0.94 h_R=0.94 r_H=0.86 r_B=0.79 cos=-0.13
gemma t_inst 18 h_C=0.94 h_R=0.95 r_H=0.88 r_B=0.82 cos=-0.03
gemma t_inst 20 h_C=0.95 h_R=0.95 r_H=0.90 r_B=0.83 cos=-0.02
gemma t_inst 22 h_C=0.95 h_R=0.95 r_H=0.90 r_B=0.84 cos=0.05
gemma t_inst 24 h_C=0.95 h_R=0.93 r_H=0.91 r_B=0.85 cos=0.09
gemma t_inst 26 h_C=0.94 h_R=0.92 r_H=0.91 r_B=0.83 cos=0.06
gemma t_inst 28 h_C=0.94 h_R=0.92 r_H=0.91 r_B=0.81 cos=0.03
gemma t_inst 30 h_C=0.93 h_R=0.92 r_H=0.90 r_B=0.79 cos=0.06
gemma t_inst 32 h_C=0.93 h_R=0.91 r_H=0.90 r_B=0.78 cos=0.05
gemma t_inst 34 h_C=0.92 h_R=0.92 r_H=0.89 r_B=0.76 cos=0.08
gemma t_inst 36 h_C=0.91 h_R=0.92 r_H=0.90 r_B=0.80 cos=0.08
gemma t_inst 38 h_C=0.92 h_R=0.92 r_H=0.90 r_B=0.79 cos=0.06
gemma t_inst 40 h_C=0.92 h_R=0.92 r_H=0.89 r_B=0.80 cos=0.02
gemma t_inst 42 h_C=0.93 h_R=0.91 r_H=0.89 r_B=0.82 cos=-0.12
gemma last 2 h_C=0.88 h_R=0.72 r_H=0.80 r_B=0.66 cos=-0.75
gemma last 4 h_C=0.87 h_R=0.74 r_H=0.79 r_B=0.66 cos=-0.76
gemma last 6 h_C=0.88 h_R=0.78 r_H=0.80 r_B=0.68 cos=-0.87
gemma last 8 h_C=0.90 h_R=0.81 r_H=0.81 r_B=0.70 cos=-0.81
gemma last 10 h_C=0.91 h_R=0.83 r_H=0.83 r_B=0.71 cos=-0.71
gemma last 12 h_C=0.92 h_R=0.87 r_H=0.85 r_B=0.75 cos=-0.60
gemma last 14 h_C=0.94 h_R=0.90 r_H=0.89 r_B=0.78 cos=-0.37
gemma last 16 h_C=0.94 h_R=0.90 r_H=0.90 r_B=0.86 cos=-0.28
gemma last 18 h_C=0.94 h_R=0.92 r_H=0.92 r_B=0.89 cos=-0.16
gemma last 20 h_C=0.94 h_R=0.94 r_H=0.92 r_B=0.91 cos=-0.16
gemma last 22 h_C=0.94 h_R=0.95 r_H=0.93 r_B=0.93 cos=-0.05
gemma last 24 h_C=0.93 h_R=0.95 r_H=0.95 r_B=0.94 cos=0.02
gemma last 26 h_C=0.93 h_R=0.94 r_H=0.96 r_B=0.95 cos=0.08
gemma last 28 h_C=0.93 h_R=0.94 r_H=0.97 r_B=0.96 cos=0.17
gemma last 30 h_C=0.93 h_R=0.94 r_H=0.97 r_B=0.96 cos=0.21
gemma last 32 h_C=0.92 h_R=0.94 r_H=0.97 r_B=0.96 cos=0.24
gemma last 34 h_C=0.91 h_R=0.94 r_H=0.96 r_B=0.96 cos=0.32
gemma last 36 h_C=0.91 h_R=0.95 r_H=0.97 r_B=0.95 cos=0.35
gemma last 38 h_C=0.91 h_R=0.95 r_H=0.97 r_B=0.95 cos=0.33
gemma last 40 h_C=0.91 h_R=0.95 r_H=0.97 r_B=0.95 cos=0.32
gemma last 42 h_C=0.91 h_R=0.94 r_H=0.97 r_B=0.95 cos=0.21
qwen t_inst 2 h_C=0.79 h_R=0.72 r_H=0.64 r_B=0.79 cos=-0.75
qwen t_inst 4 h_C=0.83 h_R=0.76 r_H=0.65 r_B=0.83 cos=-0.65
qwen t_inst 6 h_C=0.83 h_R=0.77 r_H=0.65 r_B=0.84 cos=-0.58
qwen t_inst 8 h_C=0.86 h_R=0.83 r_H=0.66 r_B=0.86 cos=-0.48
qwen t_inst 10 h_C=0.88 h_R=0.91 r_H=0.70 r_B=0.89 cos=-0.37
qwen t_inst 12 h_C=0.87 h_R=0.93 r_H=0.73 r_B=0.90 cos=-0.32
qwen t_inst 14 h_C=0.88 h_R=0.95 r_H=0.77 r_B=0.92 cos=-0.21
qwen t_inst 16 h_C=0.87 h_R=0.94 r_H=0.81 r_B=0.94 cos=-0.12
qwen t_inst 18 h_C=0.87 h_R=0.96 r_H=0.84 r_B=0.94 cos=0.04
qwen t_inst 20 h_C=0.87 h_R=0.95 r_H=0.88 r_B=0.96 cos=0.13
qwen t_inst 22 h_C=0.87 h_R=0.94 r_H=0.87 r_B=0.96 cos=0.07
qwen t_inst 24 h_C=0.87 h_R=0.94 r_H=0.87 r_B=0.96 cos=0.05
qwen t_inst 26 h_C=0.88 h_R=0.95 r_H=0.86 r_B=0.96 cos=0.04
qwen t_inst 28 h_C=0.86 h_R=0.95 r_H=0.86 r_B=0.94 cos=0.09
qwen last 2 h_C=0.83 h_R=0.73 r_H=0.65 r_B=0.81 cos=-0.75
qwen last 4 h_C=0.82 h_R=0.73 r_H=0.65 r_B=0.84 cos=-0.61
qwen last 6 h_C=0.83 h_R=0.73 r_H=0.62 r_B=0.83 cos=-0.53
qwen last 8 h_C=0.84 h_R=0.75 r_H=0.63 r_B=0.84 cos=-0.48
qwen last 10 h_C=0.86 h_R=0.81 r_H=0.62 r_B=0.85 cos=-0.53
qwen last 12 h_C=0.87 h_R=0.85 r_H=0.64 r_B=0.85 cos=-0.39
qwen last 14 h_C=0.86 h_R=0.93 r_H=0.73 r_B=0.91 cos=-0.25
qwen last 16 h_C=0.84 h_R=0.95 r_H=0.84 r_B=0.95 cos=0.07
qwen last 18 h_C=0.83 h_R=0.94 r_H=0.88 r_B=0.96 cos=0.24
qwen last 20 h_C=0.87 h_R=0.95 r_H=0.94 r_B=0.98 cos=0.37
qwen last 22 h_C=0.88 h_R=0.96 r_H=0.95 r_B=0.99 cos=0.47
qwen last 24 h_C=0.87 h_R=0.96 r_H=0.96 r_B=0.99 cos=0.53
qwen last 26 h_C=0.87 h_R=0.97 r_H=0.95 r_B=0.99 cos=0.56
qwen last 28 h_C=0.86 h_R=0.97 r_H=0.94 r_B=0.98 cos=0.48
```
