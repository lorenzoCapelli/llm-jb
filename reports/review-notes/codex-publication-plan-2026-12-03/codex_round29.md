## Round 29 · Ranked reviewer objections to PLAN-024 v3

The objections are reviewer interpretations. The facts are verified against the repository’s reports.

1. **Objection.** The headline lacks confirmation on untouched prompt families.  
   **Fact.** E-0162 reused 400 sweep prompts per model. E-0168 reused E-0154’s EST sets, which included prompts from earlier all-validation runs.  
   **Status.** Addressable by WP-S and WP6.

2. **Objection.** C2 may capture dataset cues within refusal strata, weakening the harm interpretation.  
   **Fact.** Prompt length alone reached .78–.85 held-source AUROC in E-0153. F-033 records residual question-form signal at Qwen’s causal layer (M4 .88), limiting what C1 establishes about the estimator.  
   **Status.** WP6 addresses matched prediction. Source-label validity remains a limitation.

3. **Objection.** The clamp may control refusal expression downstream, leaving the proposed mediation mechanism underdetermined.  
   **Fact.** E-0164 clamps through the final blocks. In E-0155’s Llama benign-accepted cell, a size-matched random clamp matched the \(r\) clamp’s .73 attenuation under the template-excluding push.  
   **Status.** Addressable by WP-C’s early and output-aligned clamp controls.

4. **Objection.** The behavioral result depends on how WildGuard classifies steered replies.  
   **Fact.** E-0168’s 56–66% attenuation uses WildGuard. On a separate 75-reply E-0156 audit condition, WildGuard labeled 71% as refusals versus 59% and 51% for two LLM annotators. The human check was pending.  
   **Status.** Addressable by WP-B.

5. **Objection.** Near-zero reverse behavioral attenuation at one block per model cannot establish a one-way circuit across depth.  
   **Fact.** E-0168 found −1%, +1%, and 0%. E-0169 found 5–7% reverse attenuation on early-block prefix odds. E-0164/E-0166 passed the registered full-chain rule on 0/3 models.  
   **Status.** Must be stated as a limitation.

6. **Objection.** The C3 grid counts overstate the inferential strength of the signed asymmetry.  
   **Fact.** E-0162’s 160/210, 355/378, and 88/91 ORDERED counts reuse prompts and blocks. The rule admits large negative reverse effects, and the stricter negative-tail comparison was post hoc.  
   **Status.** WP6 addresses forward inference. The reverse grid remains exploratory.

7. **Objection.** The Qwen evidence at the selected block benefits from outcome-driven layer choice.  
   **Fact.** E-0154 promoted block 16 after it passed 4/4 EST cells versus 1/4 at block 13. E-0153’s matched refused-stratum AUROC at block 13 was .725 [.47, .93].  
   **Status.** Addressable by WP6’s frozen layer and stratum choices.

8. **Objection.** The propagation result may depend on the steering dose and token position.  
   **Fact.** E-0162’s primary test pushed every prompt token at 8σ of each direction’s own spread. At the request-token readout, the same-dose ordering was inconclusive on Gemma and Qwen.  
   **Status.** WP6 addresses norm and dose sensitivity. Token-position scope remains a limitation.

9. **Objection.** The reverse result establishes a change in a fitted coordinate, leaving suppression of harm information untested.  
   **Fact.** E-0170 decomposes the same E-0162 projections. Raw \(h\) rose by .71/.64/.95 of the positive shared-\(r\) term while \(h_\perp\) fell.  
   **Status.** Must be stated as a limitation.

10. **Objection.** C4’s prefix endpoints support descriptive comparisons across models.  
    **Fact.** Llama’s one-token AUROC was .720 and its two-token AUROC was .907 (E-0163/E-0165). E-0166 also clamps the appended token. Endpoint validation covered sweep pushes.  
    **Status.** Must be stated as a limitation.

11. **Objection.** The novelty over prior harm steering is narrow unless the orthogonalized result establishes a distinct contribution.  
    **Fact.** PLAN-024 cites Zhao §3.4 for harm-induced refusal. E-0143 reports local \(h_{\rm Zhao}\)–\(h_{\rm FE}\) cosines of .17/.29/.36.  
    **Status.** Addressable by WP-Z, with WP-C needed for a harm-specific headline.

12. **Objection.** C5 is too model-dependent to validate a general harm-judgment interpretation.  
    **Fact.** E-0161’s \(h_\perp-r\) judgment contrast was −.067 on Gemma and +.179 on Qwen. E-0158’s verdicts used one full annotator.  
    **Status.** Already addressed by assigning C5 to the appendix.

**Most likely to cause rejection, in order** — lack of untouched-family confirmation, weak identification of harm in C2, and ambiguity between mediation and control of refusal expression.

