# Experiment E-0169 — PLAN-022 early blocks and windowed necessity profile of h perp r and r, three models

Status: rules preregistered 2026-12-03, before any early-block or windowed data. Requested by Lorenzo 2026-12-03
("io farei la estensione delle analisi che abbiamo fatto anche ai layer prima per tutti i modelli").
Code: scripts/plan022_early.py (hash at freeze). Outputs: /mounts/work/lorenzo/llm-jb/plan022/early/<model>/{A,M,W}/full/.

## Why
E-0162..E-0167 tested only E-0162-admitted blocks (Llama 11-31, Gemma 14-41, Qwen 14-27; AUROC of h perp r and r >= .80).
h perp r is readable (AUROC >= .80) about 3-4 blocks before r (Llama 7 vs 10, Gemma 9 vs 13, Qwen 10 vs 14). Lorenzo's
hypothesis (formulated AFTER E-0167 Gemma/Qwen results; Llama E-0167 also read before these rules): harm information is
transferred from h perp r to r, so h perp r should be needed early and stop being needed about when r is fully formed.
Cumulative ablation "from l onward" cannot localise this (from an early l it also removes the known window 14-17), hence
a windowed profile.

## Design
- Endpoints, prompts (400 S1), directions, dose, randoms, N1/N2, hooks: as E-0164 (Gemma, Qwen) / E-0166 (Llama, two-token).
  Means for mean ablation: E-0167 means.pt (same prompts, every block).
- Part A (extension of E-0164/E-0166): start blocks l = 1 .. first admitted block - 1 (Llama 1-10, Gemma 1-13, Qwen 1-13);
  the 18 E-0164 conditions per l (push h / r with clamp of the other, N1, N2, 3 random pushes; directional ablation from l).
- Part M (extension of E-0167): same early l, mean ablation of h, r, N1, N2 at blocks >= l.
- Part W (new, windowed): for every start l = 1 .. NL-3, mean ablation of u in {h, r, N1, N2} at blocks l, l+1, l+2 only.
  A_u^W(l) = refusal decrease on HR+BR under u minus max(N1, N2), as E-0167.

## Preregistered rules (per model, no pooling, no multiplicity correction)
- A: H1 and H2 exactly as E-0164, over effective EARLY start blocks. H3 dropped (uninformative, E-0166).
- M: NEC rule of E-0167 over early start blocks. DESCRIPTIVE ONLY: cumulative ablation from an early l contains the
  admitted blocks already tested, so it is not an independent test.
- W1 local necessity: for u in {h, r}: NECESSARY_LOCAL if >= 3 consecutive windows with A lower bound > 0 and A >= 0.5;
  NOT_NECESSARY_LOCAL if A upper bound < 0.5 for every window; else INCONCLUSIVE.
- W2 transfer order (main test): COM_u = sum_l l * max(A_u^W(l), 0) / sum_l max(A_u^W(l), 0). SUPPORTED if the 95%
  bootstrap CI of COM_r - COM_h is > 0; CONTRADICTED if < 0; else INCONCLUSIVE. Needs both W1 not NOT_NECESSARY_LOCAL,
  else NOT_APPLICABLE.
- W3 descriptive: last window start with A_h lower bound > 0 and A_h >= .5, versus the first block where the r AUROC
  (reports/figures/plan022_layers/auc_per_layer_h_r.csv) is within .01 of its maximum.

## Known before these rules
All E-0162..E-0167 results (admitted blocks); per-layer AUROC of h perp r and r. E-0168 running, not read.

## Limits
r(k) and h(k) at early blocks are estimated less well (AUROC .58-.80); windowed ablation can be compensated downstream
(information recomputed from other tokens or directions); first/two-token endpoints; validation prompts.

## Freeze (2026-12-03, before the full run)
- Code: scripts/plan022_early.py sha256 89aa2fba04781b40ddf70f02d17a57433910122b994c3ad06b77f963be1bc323 (uses plan022_mednec/mednec2/meanabl unchanged). Rules unchanged since da03908.
- Smoke (8 prompts, 2 early blocks, 3 windows) on the three models: runs; verdicts not evidence.
- Window check (Qwen, window at 5): median |projection - mean| on h is .006-.03 at blocks 5-7 and 3.7 at block 8 (free);
  cumulative from 5 keeps it at .01 through block 12. Baseline equals E-0164/E-0166 within .13-.43 on the smoke prompts
  (smaller smoke batches change padding; the full run uses the E-0164 batching).
- GPU budget: at most 4 GPUs (Lorenzo). Qwen then Gemma on one GPU now; Llama cell shards after E-0168 frees its GPUs.

## Results (2026-12-03; full run, 400 S1 prompts, three models)
Rules applied unchanged. Run note: Qwen and Gemma ran on GPU 4 (moved from GPU 1 after one minute because another user's
job occupied it; no data from the aborted start were kept); Llama in four cell shards on GPUs 0, 2, 3 after E-0168, merged.
Figure: reports/figures/plan022_early/early_window.{png,pdf,csv} (scripts/plot_plan022_early.py).

| | Llama | Gemma | Qwen |
|---|---|---|---|
| A: H1 h through r (early blocks) | SUPPORTED (median M_h .83) | SUPPORTED (.82) | SUPPORTED (1.07) |
| A: H2 r not through h | PARTIAL (M_r .07, gap>0 100%) | PARTIAL (.05, 83%) | PARTIAL (.07, 55%) |
| M (descriptive): cumulative h from l | NECESSARY, l = 1-5 | NECESSARY, l = 7-13 | NECESSARY, l = 6-13 |
| W1 h local (3 blocks) | INCONCLUSIVE (only window 4: A .70) | NOT_NECESSARY_LOCAL (max .26) | NECESSARY_LOCAL (windows 2-8, 10-17) |
| W1 r local | NECESSARY_LOCAL (windows 7-29) | NECESSARY_LOCAL (12-39) | NECESSARY_LOCAL (4-8, 10, 12-25) |
| W2 COM_h, COM_r, diff [95% CI] | 7.9, 16.8, 8.9 [7.7, 10.0] | 25.4, 27.8 (2.4 [-1.6, 5.1]) | 8.2, 15.0, 6.8 [6.3, 7.3] |
| W2 transfer order | SUPPORTED | NOT_APPLICABLE | SUPPORTED |
| W3 last h window vs r AUROC plateau | 4 vs 26 | none vs 28 | 19 vs 21 |

FACT
- H1 holds also when the push starts at early blocks (all three); r's push is again almost not mediated by h perp r.
- Windowed profiles: r's local necessity rises with r's readability (Llama peak A ~2.9 at windows 14-16, falling to ~1.2
  after 20; Gemma monotone rise from window 9 to 3.2 at 39; Qwen ~3 from 12 to 25, plus an early peak 5.4 at windows 5-8).
- h perp r is locally necessary only in small amounts on Llama (A .34-.70 at windows 3-5, .2-.4 at 8-12) and never above
  .26 on Gemma (negative, -.1 to -.2, at windows 6-11). On Qwen it is large at windows 2-7 (A 3-5), drops at 8-11, rises again
  to 2.5 at 16 and ends at 17 (one window, 19, A .51).
- Removing h perp r from an early block to the end is necessary on all three (part M), including Gemma, where no 3-block
  window is.

INTERPRETATION
- The preregistered transfer order holds where it applies (Llama, Qwen): the mass of h perp r necessity lies 7-9 blocks
  before that of r. On Llama it rests on small h effects (W1 INCONCLUSIVE); on Qwen much of COM_h comes from windows 2-7,
  where neither h perp r (AUROC .67-.71) nor r (.60-.62) is readable and r is itself locally necessary (windows 4-8). There
  the directions may stand for generic high-variance early structure rather than harm information; the order of the early
  peaks (h at 2, r at 4) is the same, but this part of the support is weak evidence for a harm -> refusal transfer.
- The cleanest pattern is Qwen's second phase: h perp r needed at 12-17, while r's AUROC climbs (.66 -> .90), and no longer
  after r's plateau (21). This fits "h is read first and passed on to r", but it was formulated after E-0167.
- Gemma: h perp r matters only as a whole (removed everywhere from l), not in any 3 consecutive blocks: a distributed or
  redundant role, compatible with a transfer spread over many blocks but not testable with this window.
- r is needed where it is being built (rising AUROC), on all three; on Llama its local necessity falls once readable.
