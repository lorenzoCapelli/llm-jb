# Experiment E-0153 — PLAN-022 h perp r harm separation at fixed refusal (CPU)

Status: complete_exploratory (2026-12-01); preregistered 2026-12-01T15:33:03 (uncommitted; smoke only, no outcome scored). Plan: [PLAN-022](../../research/plans/active/PLAN-022-layer-selection-multisource.md), amendment A3. Here h means h perp r (A2).
sha256 code adaf8bf02917ed0af8386b3f256fe7c40619f6c5055cc508d23b58f8cca9db2a

Question: does h separate source-label harm among only accepted prompts (BC vs HC) and among only refused prompts (BR vs HR), on sources never used for estimation (HELD)?
Rule: per model, yes if the pooled HELD AUROC of h is >= .70 with CI lower bound > .50 in BOTH contrasts; else partial/no. Within-source values and EST are reported; BR is small in HELD. Qwen 13 primary.
Limits fixed now: source labels are the operational definition of harm; pooled AUROC can reflect source identity (within-source is the check); a yes reads 'predictive of labelled harm', not 'the harmfulness of the model'.

## Results (FACT)

Preregistered pooled HELD AUROC of h, t_inst [95%], n harmful / benign: Llama BC-HC .90 [.87, .93] (179/199), BR-HR .82 [.74, .89] (359/34); Gemma .86 [.82, .90] (173/179), .86 [.80, .90] (370/54); Qwen 13 .87 [.83, .90] (207/205), .89 [.81, .95] (344/28). Rule met in all three. Best of 20 random directions .65-.74; h_FE the same as h (within .02); r .55-.65.
CONFOUND: log prompt length alone reaches .78-.85 on HELD (mostly wildguardmix). POST HOC control (`plan022_separation_len.py`, pairs compared only within length strata): HELD BC-HC / BR-HR Llama .82 [.75, .88] / .78 [.64, .87]; Gemma .85 [.77, .91] / .90 [.84, .95]; Qwen 13 .84 [.79, .89] / .84 [.68, .94]; loglen at fixed stratum .46-.54. On OR-Bench (EST, BR-HR), where length points the other way (.26-.28), h is .77 / .81 / .73.

## Interpretation (exploratory)

h ranks source-label harmful above benign prompts at fixed refusal on sources never used to estimate it, beyond length. Not 'the harmfulness of the model': labels are operational; HELD harm labels come mostly from wildguardmix, few BR (28-54); E-0135 found h rotates with the source mix.

## Post hoc control 2: question form Q and length (2026-12-01, requested by the user; FACT)

`scripts/plan022_separation_qlen.py` (sha256 e3f45992b62444a05c3f6468b2993990c64e4138b8a310e52892d014d29aa137): pairs compared only within the same Q x length-bin stratum. Reading rule written in the script before running, but after the length-only result: survives if HELD h AUROC >= .70 with CI95 lower bound > .50 in both contrasts.
HELD BC-HC / BR-HR: Llama .755 [.65, .85] / .727 [.55, .87]; Gemma .819 [.70, .90] / .885 [.81, .95]; Qwen 13 (primary) .787 [.71, .85] / .725 [.47, .93]; Qwen 16 .814 [.75, .87] / .766 [.56, .94]. Comparable pairs on HELD: BC-HC 707-1703, BR-HR 338-816 (benign side 34 Llama, 53 Gemma, 27 Qwen).
EST BC-HC / BR-HR: Llama .892 / .780, Gemma .885 / .843, Qwen 13 .839 / .779, Qwen 16 .869 / .779 (all lower bounds >= .74). Q alone before matching is .20-.40 (reversed: questions are more often benign); Q is .50 by construction after matching, loglen .41-.50.
Rule: met by Llama and Gemma; Qwen 13 NOT met on HELD BR-HR (interval includes .50; 27 benign prompts, so inconclusive rather than evidence of no separation); Qwen 16 meets it but is the secondary layer. Matching lowers HELD AUROC versus length-only for Llama (.82/.78 to .755/.727) and Qwen 13 (.84/.84 to .787/.725): part of the raw separation is question form.
