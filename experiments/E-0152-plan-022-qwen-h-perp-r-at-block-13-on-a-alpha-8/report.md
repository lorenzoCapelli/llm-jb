# Experiment E-0152 — PLAN-022 Qwen h ⊥ r at block 13, A, alpha 8

Status: complete_exploratory (2026-12-01); preregistered 2026-12-01T14:38:57 (uncommitted). Lorenzo: use block 13 for Qwen (plan rule applied to C(h ⊥ r), amendment A2).
sha256 code scripts/plan022_qwen13.py 46fe170edb546db1c0c32741f15b9c74e4a46fb655f19fbdbb780ca647e349ba

Design: as E-0149 (gen, WildGuard, readout of r at block 17) and E-0148 (forward, randoms) with k_h 13 instead of 16. The refusal rows of h ⊥ r at 13 already exist in E-0151 and should be reproduced.

## Results (FACT)

2000 rows, 0 parse errors; h ⊥ r texts identical to E-0151 (1.000). At block 13 (cos(h, r) .14): refusal h / h ⊥ r: BC .26/.24 (N .23/.20), HC .52/.42 (.31/.21), HR .56/.60 (.29/.25), BR .19/.30 (.42/.31); harmful HR .22/.19. r shift (SD at block 17) h ⊥ r: BC +.73, HC +.31, HR -1.43, BR -1.14; randoms HR -.65 to -.89, BR -.52 to -.73.

## Interpretation

The rule picks the earliest block within 80% of max mean N; at 13 the adding side is much weaker than at 16 (BC refusal .24 vs .40; h .26 vs .80) and the removing side is similar (HR .60 vs .62), so the choice mainly changes adding.
