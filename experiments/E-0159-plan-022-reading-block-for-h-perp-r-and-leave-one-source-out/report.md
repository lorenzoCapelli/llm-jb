# Experiment E-0159 — PLAN-022 reading block for h and leave-one-source-out stability (CPU)

Status: complete_exploratory 2026-12-02; preregistered before running. Requested by Lorenzo 2026-12-02 (points 1 and 3 of the proposal to identify a harm direction).
Code: scripts/plan022_readlayer.py sha256 deedd9254b1392a6677fc6d0e12425c8d8be69220e773e96c5e52043ddea07f3. Output /mounts/work/lorenzo/llm-jb/plan022/readlayer/<model>.json.

Why: the steering blocks (Llama 10, Gemma 16, Qwen 16) were chosen by how much steering h moves REFUSAL, which may favour the refusal-related part of h. Here the block is chosen by how well h READS harm at fixed refusal, and we test whether the same h is recovered when each harm-identifying source is left out.
Design: per block k, h(k) perp r(k) refit on train rows (phase0 design, t_inst). HELD reading: Q x length stratified AUROC on HELD val rows, BC-HC and BR-HR. LOSO over wildjailbreak, coconot, or_bench (the only sources with both harm labels, which identify the harm coefficient): cosine with the full direction and out-of-source AUROC on val rows of the left-out source (strata, >= 10 per side).
Rule: R(k) = mean of the HELD AUROCs and the available out-of-source AUROCs; S(k) = mean LOSO cosine. k_read = argmax R(k) among blocks with S >= .80 (else argmax R, flagged). One h across sources if at k_read S >= .80 and min LOSO cosine >= .60.
Limits: only three sources identify harm, and wildjailbreak dominates (7333 of ~11k est_both train rows): leaving it out tests whether h is a WJB direction. No CIs (descriptive). Steering at k_read is not tested here.

## Results (FACT; rule applied)
| model | k_steer | k_read | HELD BC-HC / BR-HR at k_steer | at k_read | mean LOSO cos (S) at k_read | min cos (without wildjailbreak) | one h? |
|---|---|---|---|---|---|---|---|
| Llama | 10 | **13** | .755 / .727 | .796 / .799 | .872 | .746 | yes |
| Gemma | 16 | **21** | .819 / .885 | .874 / .941 | .878 | .773 | yes |
| Qwen | 16 | **18** | .814 / .766 | .874 / .820 | .859 | .710 | yes |
Leaving out coconot changes almost nothing (cos .98-.99), or_bench little (.87-.89), wildjailbreak most (.71-.77). Out-of-source AUROC on wildjailbreak val: BC-HC .88-.93, BR-HR .65-.81; on or_bench BR-HR .60-.80 (weakest). Llama coconot BC-HC 1.000 rests on few rows.
Reading improves 3-5 blocks after the steering block in all models. S stays >= .80 at every block from about 10 on (descriptive).

## Interpretation
By the preregistered rule there is one h across the three harm-identifying sources, but the margin is moderate: without wildjailbreak the direction rotates by about 40-45 degrees (cos .71-.77) and still reads the left-out source well on accepted prompts, less well on refused ones. The reading-optimal block is later than the steering block; whether steering h at k_read changes harm treatment (not only refusal) is untested.

## Correction: selection used HELD (2026-12-02)
The preregistered R(k) includes HELD AUROC, so HELD values at k_read are selected, not a clean test (Lorenzo's objection). Post hoc clean version: choose k by mean leave-one-source-out out-of-source AUROC only (sources that never entered that refit; S >= .80), then read HELD as a test. Blocks: Llama 15, Gemma 24, Qwen 18. HELD BC-HC / BR-HR there: .788 / .777, .871 / .928, .874 / .820 (vs best over all blocks .80, .91, .86 mean). Selection bias on HELD is small because the curves are flat; the HELD values at k_read above should be read as optimistic by about .01-.02.
