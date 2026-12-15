# Experiment E-0167 — PLAN-022 necessity of h perp r and r by position-wise mean ablation, three models

Status: rules preregistered 2026-12-03 before any mean-ablation data. Requested by Lorenzo 2026-12-03 ("procedi con i due
esperimenti") after E-0164/E-0166. Code: scripts/plan022_meanabl.py (hash at freeze).
Outputs: /mounts/work/lorenzo/llm-jb/plan022/meanabl/<model>/full/.

## Why
E-0164/E-0166 tested necessity by directional ablation (projection set to 0). That removes both the prompt-specific
information and the common offset of the projection. On Llama, ablating h perp r RAISED refusal on every cell; on Qwen
from block 19; H3 verdicts hinged on single marginal blocks. Mean ablation removes only the prompt-specific part.

## Design
- Models: Llama (two-token endpoint, E-0165 keys), Gemma and Qwen (first-token endpoint, E-0163 sets); exact lo as E-0164/E-0166.
- Prompts: 400 S1. Blocks: E-0162 admitted; start block l = every admitted block but the last (as E-0164).
- Directions per block as E-0164: hp(k), r(k); controls N1, N2 (seeds 7001/7003).
- Means: one unsteered pass over all 400 prompts (pooled over cells). Per direction u, block k and position from the end
  j (j = 0 is the last token) for j < J (J = shortest real length over the 400 prompts), mean projection over prompts;
  one pooled mean over all real tokens with j >= J. For Llama, the same separately for each appended first token a.
- Condition mabl_u(l): at the input of every block k >= l, the projection on u(k) of every real token is set to its mean
  (implemented as the E-0164 clamp with the mean as target). No push.
- A_u(l) = mean aligned shift on HR+BR (refusal decrease) under mabl_u(l) - max of the same under mabl_N1(l), mabl_N2(l).
  Bootstrap over prompts stratified by cell, 2000 draws, 95% percentile CI.

## Preregistered rules (per model, per u in {h perp r, r})
- NECESSARY: at least 3 consecutive start blocks with A lower bound > 0 and A >= 0.5 (log-odds).
- NOT_NECESSARY: A upper bound < 0.5 at every start block.
- otherwise INCONCLUSIVE.
- Main question: is h perp r NECESSARY under mean ablation? Expected and secondary: r NECESSARY.
- Order (descriptive, no verdict): last start block of the last qualifying run for h perp r vs r.
- Descriptive: complied-cell shift (BC/HC), per-cell shifts, comparison with directional ablation (E-0164/E-0166).
- No multiplicity correction; per-model verdicts.

## Known before these rules
E-0164/E-0166 directional-ablation results (all), including h perp r necessity: Gemma positive and decaying to 36,
Qwen positive 14-18 then negative, Llama negative 11-20.

## Limits
Mean ablation keeps the mean but also removes within-cell variance; first-token / two-token endpoint (E-0163/E-0165);
validation prompts; means from the same 400 prompts used for the effect (no held-out mean).

## Freeze (2026-12-03, before the full run)
- Code: scripts/plan022_meanabl.py sha256 96f39fe6a7a272d14c6f6bb04ff8e71dee4e79ebc968683f5be6edb1516aea75 (uses plan022_mednec.py, plan022_mednec2.py unchanged). Rules unchanged since c375490.
- Smoke (8 prompts, 2 blocks) on the three models: runs; verdicts not evidence. J (shortest length) smoke: Gemma 15, Qwen 20.
- Hook check (Qwen, 8 prompts, l 16): at blocks 16, 20, 27 the projection on u equals its mean target within bf16 rounding
  (max |diff| .1-3.2 on real tokens vs typical |proj| 1.5-89); block 15 untouched.
- Llama run split by cell on 4 GPUs after a single means pass (shards share means.pt).

## Results (2026-12-03; run on commit 0bda615)
Rules applied unchanged. Tables: /mounts/work/lorenzo/llm-jb/plan022/meanabl/<model>/full/table.csv (A, CI, raw shift per cell).
Run note: to keep to 4 GPUs (Lorenzo's request mid-run) the Llama HC shard was stopped after start and rerun alone on a
freed GPU; shards are independent (sharded == unsharded checked in E-0166), the first runner's "llama FAILED" is its
merge without that shard; the final merge/score ran after all four shards.

| model | h perp r | qualifying blocks (h) | r | qualifying blocks (r) |
|---|---|---|---|---|
| Llama | INCONCLUSIVE | none (A .32 [.14, .52] at 11, .23 [.04, .44] at 12, ~0 from 14) | NECESSARY | 11-30 (A 1.2-3.7) |
| Gemma | NECESSARY | 14-16 (A .51-.53, lower bounds .30-.33) | NECESSARY | 14-40 (A 2.4-3.6) |
| Qwen | NECESSARY | 14-17 (A 1.5-1.7) | NECESSARY | 14-26 (A 3.2-4.7) |

### FACT
- Mean-ablating h perp r lowers refusal on HR+BR at early blocks in all three models (positive A with CI above 0: Llama 11-12,
  Gemma 14-37, Qwen 14-17 and 19, 22-23); it crosses the .5 threshold for 3 consecutive blocks only in Gemma (by .01-.03)
  and Qwen. Qwen: A drops from 1.67 (l 17) to -.26 (l 18). No model shows negative A beyond -.26 (cf. directional
  ablation in E-0164/E-0166: Llama -1.38, Qwen -.93).
- Raw shifts: mean-ablating h perp r moves benign-complied prompts toward refusal (BC: Gemma +1.0, Qwen +8.1, Llama +.5 at
  the first block) and HR toward compliance (Gemma -1.2, Qwen -2.7, Llama -.8). Mean-ablating r: BC +5.5 to +11.5, HR
  -1.9 to -6.2 at every block.

### INTERPRETATION
- Removing the prompt-specific part of h perp r (keeping its mean) makes prompts converge toward an average refusal level:
  h perp r carries harm information that refusal needs, at early blocks only (Gemma/Qwen; weak and below threshold in
  Llama at its first admitted blocks). The directional-ablation "anti-necessity" (E-0164/E-0166) was the mean offset.
- Necessity of h perp r is confined to early blocks (Gemma <= ~21 with A >= .38, Qwen <= 17), while r is necessary at every
  block: consistent with h perp r upstream of r.
- Llama caveat: E-0162's admitted set starts at block 11, while E-0154 used block 10 for h; the h perp r information may
  be used earlier than the tested range. Gemma's verdict sits within .03 of the threshold.
