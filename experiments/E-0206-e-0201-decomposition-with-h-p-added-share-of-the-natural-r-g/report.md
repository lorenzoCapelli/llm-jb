# Experiment E-0206 — Share of the natural r gap carried by the harm plane (h perp r + h_P)

Status: complete 2026-12-14 (preregistered before any E-0206 number). Requested by Lorenzo ("si lancia la scomposizione con
h_P"). Parents: E-0201 (method, prompts, baseline), E-0204 (h_P at block l). Descriptive, GPU (forward + backward only).
Code: scripts/e0206_rdecomp_hP.py sha256 177fc47b271d8b1d74d21bb850a44beac353dbfee2a3782475bbd1d4c0662d4a (frozen before the run). Outputs: /mounts/work/lorenzo/llm-jb/e0206/<model>/.

## Why
Steering experiments (E-0177, E-0204) show that harm directions CAN move r. For the paper we need how much of the r
signal they carry in the intact model. E-0201 attributed ~15% of the natural HR-BC r gap to h perp r. h_P, nearly
orthogonal to h perp r and also causal (E-0204), could carry part of the "rest". This gives the share carried by the
2D harm plane.

## Design (identical to E-0201 except the components)
- Prompts: E-0177 behaviour sample (100 per cell). Readout: r(NL-1) at the input of the last block, last prompt token.
- Integrated gradients from a BC-mean baseline to the prompt at the input of block l (11 / 16 / 16), NSTEP 8.
- Orthonormal components at block l: r = r(l); h = h perp r(l); p = h_P(l) orthogonalised to h; rest. Plane = h + p.
  Alternative order (descriptive): P = h_P alone; h2 = h perp r orthogonalised to h_P.
- Shares of the attributed gap (group mean minus BC mean) for HR, BR, HC; by region (content, t_inst, tail).
  Bootstrap 2000 draws over prompts within cell, seed 2029.
- Pipeline check: h and r terms must reproduce E-0201 (per-prompt correlation of attr_total, h|t_inst, r|content ~1).

## Reading fixed in advance (HR - BC gap, per model)
- p share (what h_P adds beyond h perp r): CI lower > .05 -> h_P carries a non-negligible extra part of the natural
  refusal signal; CI upper < .05 -> negligible; else inconclusive.
- Plane share is reported as the paper's number for "how much of the natural r gap the harm readings carry".
- BR - BC (over-refused benign) reported the same way, descriptive.

## Limits
Linear attribution at one block; IG path from a BC-mean baseline; h_P is a noisy ridge vector (E-0203: about half of
its norm is noise), which biases its share toward zero; WildGuard cells from E-0177.

## Results (2026-12-14, 19:51-20:20; GPUs 6-7; metrics.json here)

Execution: 400 prompts per model; completeness corr .97 / 1.00 / 1.00 (Gemma / Llama / Qwen), median ratio ~1.00; the
h and r terms reproduce E-0201 exactly (per-prompt corr 1.000). cos(h_P, h perp r) at l .08 / .10 / .11.

### Shares of the natural r gap (point [95% CI])
| gap | component | Llama | Gemma | Qwen |
|---|---|---|---|---|
| HR - BC | h perp r | .15 [.14 .17] | .14 [.10 .18] | .17 [.15 .19] |
| | p (h_P beyond h perp r) | .018 [.015 .022] | .005 [.002 .008] | .009 [.007 .011] |
| | **harm plane (h + p)** | **.17 [.15 .19]** | **.14 [.10 .19]** | **.18 [.16 .20]** |
| | r already at block l | .60 | .21 | .49 |
| | rest | .24 | .65 | .33 |
| | h_P alone (alt. order) | .030 | .009 | .020 |
| BR - BC | harm plane | .11 [.07 .14] | .07 [.00 .14] | .12 [.09 .15] |
| | of which p | .018 | .007 | .012 |

Reading (fixed in advance): p share CI upper < .05 on all three models -> h_P carries a NEGLIGIBLE extra part of the
natural refusal signal. HC - BC gaps are small (Gemma 16 units, unstable shares) and not read.

### Interpretation
- FACT: in the intact model the two harm readings together carry 14-18% of the natural r gap between harmful-refused
  and benign-complied prompts, and 7-12% for over-refused benign prompts; h_P adds 0.5-2 points to h perp r.
- INTERPRETATION: h_P is a working lever when pushed (E-0204) but has little natural variance (sigma_P ~ 1/4-1/5 of
  sigma_h), so it moves r little in ordinary prompts. The number for the paper is the plane share (~15-18%): harm
  readings are a real but minor input to the natural refusal signal at block l; most of the gap is already on r at
  block l or in directions we have not identified (E-0201 earlier blocks: at blocks 4-10 almost all of it is "rest").
- Limits as preregistered; h_P's share is biased toward zero by its noise (E-0203).
