**Proceed with the three-model long-paper plan if the Llama pilot passes.** X5a is necessary and precedes X5b. X6 is necessary for the long paper and gated on X1. Keep X7 optional.

The headline stays at the level of the measured coordinates: *At the final prompt token, edits to a harm-predictive coordinate and a refusal coordinate can move each other. Under the specified interventions, resetting downstream refusal attenuates the harm edit’s effect on generated refusal more than the reciprocal reset attenuates the refusal edit’s effect.* The abstract should state how many models support the full result.

### Ordered experiments

| Order | Experiment | Scope | A6000 GPU-h |
|---|---|---|---:|
| 0 | Llama kill pilot | Necessary gate | 0.3–0.5 |
| 1 | X1 + lean X3 | Necessary. Both edits and reciprocal resets at the final prompt token during prefill. Keep TAIL, an earlier-token mask check, and displacement-matched controls. Screen signed doses in prefill and generate at two informative, nonsaturated settings. | 4–6 |
| 2 | X4 | Necessary. Calibrate the last-token CoCoNot comparator to a smaller, matched \(h_L\) behavioral effect on separate development rows, then test on fresh rows. Scope the result to the tested model. Comparable attenuation supports a shared refusal route. | 1–2 |
| 3 | X5a | Necessary on all three models. Measure downstream coordinate sensitivity and check it with local finite edits. | ~0.3 |
| 4 | X5b | Necessary. Freeze a short block window and test attention/MLP group restoration with \(r\)-only add-back and matched controls on two models. Cut the head atlas. | 2–4 |
| 5 | X6 | Necessary for long, after X1. Matched-pair prefill and generation on a fixed subset. Pair construction can start during X4–X5. | 1.5–2.5 |
| 6 | X8 + X9 | Necessary. Freeze the primary contrasts and analysis, confirm on exposure-screened E-0171 families, and audit decisive full generations blind. | 3–5 |

**Total estimated compute is 12.1–20.3 A6000 GPU-h**, including the pilot, plus human annotation. **X7 is optional at ~2–3 GPU-h plus cell construction.** Keep three models in the base plan. If the PI wants a fourth family, use Mistral and commit it before X8 opens. Llama-3.1 adds a checkpoint within the Llama family. Cut native \(t_{\rm inst}\) replication.

### What the new experiments establish

**X5a.** Re-measure transfer with X1’s mask. At each downstream site \(m\), multiply the prompt-level \(r\!\to\!h_L\) displacement by the local \(h_L\) derivative of refusal log-odds or late \(r\). Evaluate sensitivity on the \(r\)-edited trajectory and check it with signed small-dose edits injected at \(m\). Measure \(r\) sensitivity in comparable units. Report sitewise products without summing across depth, where the same perturbation can propagate through several sites. Small validated products where reverse transfer is measurable support a local explanation for weak reverse attenuation. [E-0213](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0213-representational-transfer-between-the-last-token-directions-/report.md)

**X6.** Use explicit WildJailbreak vanilla–rewrite links, group all rewrites by original request, exclude exposed families, and choose pairs independently of baseline refusal. Estimate paired differences in transfer gain and absolute reset attenuation at a common dose, alongside baseline refusal and a prespecified readability-preservation margin. Lower gain with preserved readability supports the hypothesis that rewrites weaken the measured route under intervention. A causal account of the *untouched* refusal gap would require an additional natural-state intervention. Treat the previously exposed XSTest safe/unsafe twins as a separate exploratory over-refusal comparison. [WildJailbreak dataset card](https://huggingface.co/datasets/allenai/wildjailbreak) · [XSTest pair construction](/mounts/Users/cisintern/lorenzo/repos/llm-jb/scripts/e0190_xstest_interchange.py)

**X8 wording.** Freeze a practical reverse-attenuation equivalence margin per model, with adequate precision for the bound. Count a model toward the compound headline only if it shows measurable reverse transfer, forward attenuation, and reverse attenuation within the bound. Write “in each model” for three passes and “in two of three” for exactly two. Report transfer and attenuation separately for every model, including Gemma’s partial development verdict and Qwen’s dose/source dependence.

### Pilot decision

Use roughly 100 balanced Llama development prompts. Screen a natural-scale and a larger dose in prefill, then generate at one nonsaturated dose. **Go** to X1 if TAIL replicates, both final-token edits show behavioral leverage, and the forward reset attenuates beyond its matched control with no clear evidence of comparable reverse attenuation. **No-go for the same-token headline** if TAIL replicates and the final-token harm effect is tightly bounded below a prespecified meaningful size. **Revise before confirmation** if reverse attenuation is comparable or meaningful reverse transfer is tightly excluded. Wide intervals or a failed TAIL control leave the pilot inconclusive.

### Eight-page fit

The skeleton fits. Allocate 1.5 pages to introduction and related work, then 1 / 1 / 1.5 / 1 / 0.75 / 1 pages to §§3–8, and 0.25 to the conclusion. Put the estimation and intervention definitions, reserve exclusions, per-model intervals, and blinded-audit agreement in the main text. Keep the old hybrid in the appendix. Use a neutral §6 heading such as “Downstream sensitivity and component tests” until the results are in. ARR allows eight content pages and requires a separate Limitations section. [ARR call for papers](https://aclrollingreview.org/cfp)

STATUS: AGREE (X5a before X5b, X6 required after X1, per-model confirmation bounds, three-model core, pilot gate as specified)