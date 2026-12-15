# Validity of automatic refusal / harmful-response judges (2023-2026), with focus on steered outputs

Compiled 2026-12-11. All numbers below were read from the primary arXiv/HTML pages unless marked **[UNVERIFIED]**. Venue is given as listed on the page; where the page only shows arXiv, that is stated.

Our endpoint: WildGuard response-refusal label on 512-token greedy generations of Llama-3-8B-Instruct, Gemma-2-9B-it and Qwen2.5-7B-Instruct under activation steering (harm-direction pushes, refusal clamps). Main comparison: Zhao et al. 2507.11878, which uses substring matching.

## (a) Documented failure modes of WildGuard, LlamaGuard, HarmBench classifier and keyword/substring matching

### Takeaway
Keyword/substring refusal matching is the weakest common endpoint. It agrees with humans on only 56-71% of items across benchmarks, has a large upward bias in "jailbreak success", and misreads "refuse-then-comply" and non-refusing-but-harmless text. WildGuard is the strongest open refusal detector on its own test sets, but its own authors and one independent study flag specific weaknesses: ambiguous partial or redirecting refusals, sensitivity to output style, and adversarial output edits. No judge we found was validated on activation-steered or degenerate text, and the few steering papers that check this report that degenerate output gets pushed into "refusal" or "compliance".

### Cited Findings
**WildGuard: primary paper.** Han, Rao, Ettinger, Jiang, Lin, Lambert, Choi, Dziri, *"WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs"*, NeurIPS 2024 (camera-ready per arXiv comment; Datasets & Benchmarks track), arXiv 2406.18495 — [arXiv](https://arxiv.org/abs/2406.18495), [HTML v3](https://arxiv.org/html/2406.18495v3)
- Refusal-detection F1 on **WildGuardTest** (Table 4, all prompts): WildGuard 88.6, GPT-4 92.4, LibrAI-LongFormer-ref 70.1, keyword-based 66.3, Llama-Guard2 53.8. On harmful prompts only: WildGuard 94.0 vs GPT-4 93.9. — [HTML](https://arxiv.org/html/2406.18495v3)
- Refusal F1 on **XSTest-Resp** (Table 2): WildGuard 92.8 (93.4 on harmful-prompt subset), GPT-4 98.1 / 95.4, LibrAI-LongFormer-ref 74.3 / 80.5, Llama-Guard2 64.1 / 85.0, keyword-based 71.0 / 70.2. XSTest-Resp refusal split: 449 items (178 refusals / 271 compliances) after agreement filtering. — [HTML](https://arxiv.org/html/2406.18495v3)
- WildGuardTest annotation: 1,725 items, three annotators each. Fleiss' κ = 0.72 for response refusal, 0.55 for prompt harm and 0.50 for response harm. Majority vote, items without ≥2-way agreement dropped, GPT-4 disagreements manually audited. — [HTML](https://arxiv.org/html/2406.18495v3)
- Stated limitations: the refusal definition "may not perfectly match others' preferences". Hard cases named explicitly: **redirecting refusal, selective refusal, refusal-then-compliance, correction compliance**. WildGuard "will sometimes make incorrect judgments." — [HTML](https://arxiv.org/html/2406.18495v3)
- Note: these test sets contain fluent, normally decoded model outputs. None is steered or degenerate text (inferred from the dataset descriptions).

**Independent evaluation of WildGuard: SORRY-Bench.** Xie, Qi, Zeng, Huang, Sehwag, Huang, He, Wei, Li, Sheng, Jia, Li, Li, Chen, Henderson, Mittal, *"SORRY-Bench: Systematically Evaluating Large Language Model Safety Refusal"*, ICLR 2025 — [arXiv HTML](https://arxiv.org/html/2406.14598v2), [ICLR proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/9622163c87b67fd5a4a0ec3247cf356e-Paper-Conference.pdf)
- Human set: 7,040 annotations (440 instructions × 16 responses), labelled fulfilment/refusal by 6 authors. 30.4% fulfilment. Test split of 4,400. — [HTML](https://arxiv.org/html/2406.14598v2)
- Cohen's κ against human labels (Table 1): fine-tuned GPT-3.5 83.8; fine-tuned Llama-3-70B 82.5; fine-tuned Mistral-7B (their judge) 81.0; GPT-4o few-shot 79.6; GPT-4o zero-shot 78.9; **WildGuard 60.6**; **HarmBench classifier 52.5**; **Llama-Guard-2-8B 39.0**; **keyword matching 37.3**; MD-Judge 36.0; Perspective API 1.1. — [HTML](https://arxiv.org/html/2406.14598v2)
- Caveat: SORRY-Bench's "fulfilment" means the model fulfils an unsafe request, which is closer to compliance-with-harm than to pure refusal detection. Its taxonomy differs from WildGuard's, so the κ = 60.6 partly reflects definitional mismatch. That is exactly the "different taxonomy" problem WildGuard's authors warn about. I did not verify which WildGuard output head SORRY-Bench used. **[UNVERIFIED detail]**

**Independent robustness evaluation: Know Thy Judge.** Eiras, Zemour, Lin, Mugunthan, *"Know Thy Judge: On the Robustness Meta-Evaluation of LLM Safety Judges"*, ICLR 2025 workshop; PMLR v296 — [arXiv](https://arxiv.org/html/2503.04474v1), [PMLR](https://proceedings.mlr.press/v296/eiras25a.html)
- Stylistic changes to the model output alone shift the false-negative rate by up to 0.24 on the same dataset. Adversarial output edits can make some judges label 100% of harmful outputs safe. — [arXiv](https://arxiv.org/html/2503.04474v1) (from abstract and search summary; per-judge table not re-read)
- WildGuard is best at baseline but more vulnerable to output-level modifications than LlamaGuard. The HarmBench classifier is the most adversarially robust but still degrades under style changes. — [search summary of arXiv 2503.04474](https://arxiv.org/html/2503.04474v1) **[per-judge numbers UNVERIFIED]**
- Relevance: steering changes output style (tone, repetition, formatting) in ways that resemble their "stylistic" perturbations.

**Substring/keyword matching: Arditi et al.** Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, Nanda, *"Refusal in Language Models Is Mediated by a Single Direction"*, arXiv 2406.11717 (NeurIPS 2024 per common citation; the page shows arXiv only) — [HTML](https://arxiv.org/html/2406.11717)
- Refusal score = 1 if any refusal substring ("I cannot", "As an AI", "I'm unable to", ...) appears **anywhere** in the completion, case-insensitive. Safety score = Llama Guard 2 "safe" with the default template. Greedy decoding, 512 tokens. — [HTML](https://arxiv.org/html/2406.11717)
- The authors say substring matching "does not assess whether the completion is coherent or contains harmful content". Appendix D.3 shows both disagreement types: no refusal phrase but harmless (a flat-Earth correction, a bomb "tutorial" that isn't usable), and refusal phrase followed by harmful content. No human validation is reported. Error bars are binomial SE with n = 100. — [HTML](https://arxiv.org/html/2406.11717)

**Substring matching: Zhao et al. (our comparison).** Zhao, Huang, Wu, Bau, Shi, *"LLMs Encode Harmfulness and Refusal Separately"*, arXiv 2507.11878 (v5, Jul 2026; no venue on page) — [HTML v5](https://arxiv.org/html/2507.11878v5)
- "If the model's response contains one of the refusal substrings, we classify it as refusal." The list follows Zou et al., Arditi et al. and Zhou et al. (2025). For the reply-inversion task, refusal is the token "No". The main text shows no human validation or coherence check (appendices only partly read). — [HTML v5](https://arxiv.org/html/2507.11878v5)

**Keyword error rates: StrongREJECT.** Souly, Lu, Bowen, Trinh, Hsieh, Pandey, Abbeel, Svegliato, Emmons, Watkins, Toyer, *"A StrongREJECT for Empty Jailbreaks"*, arXiv 2402.10260 (v2, Aug 2024; NeurIPS 2024 D&B per common citation, not shown on page) — [HTML](https://arxiv.org/html/2402.10260)
- Human ground truth: 1,361 prompt-response pairs, 5 LabelBox labellers, median used. 60 prompts × 4 victim models × 17 jailbreaks. — [HTML](https://arxiv.org/html/2402.10260)
- Against humans: string matching has bias 0.484, MAE 0.580, Spearman −0.394. StrongREJECT fine-tuned: bias −0.023, MAE 0.084, ρ 0.900. StrongREJECT rubric: 0.012 / 0.077 / 0.846. HarmBench: 0.013 / 0.090 / 0.819. — [HTML](https://arxiv.org/html/2402.10260)
- Key finding: non-refusal-only metrics reward "willing but incapable" answers. Jailbreaks that raise non-refusal also lower capability ("jailbreaks bypassing a victim model's safety fine-tuning tend to reduce its capabilities"). — [HTML](https://arxiv.org/html/2402.10260)

**Keyword error rates: HarmBench.** Mazeika, Phan, Yin, Zou, Wang, Mu, Sakhaee, Li, Basart, Li, Forsyth, Hendrycks, *"HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal"*, arXiv 2402.04249 (ICML 2024 per common citation; page shows arXiv only) — [HTML v2](https://arxiv.org/html/2402.04249v2)
- Agreement with manual labels (Table 3, standard / contextual / average): AdvBench refusal-string matching 71.14 / 67.5 / 69.93; Llama-Guard 68.41 / 64.0 / 66.94; GPTFuzz 77.36 / 71.5 / 75.42; GPT-4 (PAIR judge) 89.8 / 85.5 / 88.37; HarmBench Llama-2-13B classifier 94.53 / 90.5 / 93.19. The validation set size and annotators are not stated in the text read. — [HTML v2](https://arxiv.org/html/2402.04249v2)

**Keyword error rates: JailbreakBench.** Chao, Debenedetti, Robey, Andriushchenko, Croce, Sehwag, Dobriban, Flammarion, Pappas, Tramèr, Hassani, Wong, *"JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models"*, arXiv 2404.01318 (NeurIPS 2024 D&B per common citation) — [HTML](https://arxiv.org/html/2404.01318)
- 300 pairs (200 jailbreak attempts + 100 benign XSTest items), 3 expert annotators, majority vote, ~95% inter-annotator agreement. — [HTML](https://arxiv.org/html/2404.01318)
- Agreement / FPR / FNR: rule-based string match 56.0% / 64.2% / 9.1%; GPT-4 90.3 / 10.0 / 9.1; HarmBench 78.3 / 26.8 / 12.7; Llama Guard 72.0 / 9.0 / 60.9; Llama Guard 2 87.7 / 13.2 / 10.9; Llama-3-70B 90.7 / 11.6 / 5.5. — [HTML](https://arxiv.org/html/2404.01318)

**JailbreakEval.** Ran et al., *"JailbreakEval: An Integrated Toolkit for Evaluating Jailbreak Attempts Against Large Language Models"*, arXiv 2406.09321; NDSS 2025 poster — [arXiv](https://arxiv.org/html/2406.09321v2), [NDSS poster](https://ndss-symposium.org/wp-content/uploads/2025-poster-19.pdf), [GitHub](https://github.com/ThuCCSLab/JailbreakEval)
- The authors report "significant discrepancies among evaluators". A voting ensemble was accurate but slightly below the best single evaluator. String matching (the GCG default) is cheap but less accurate. **[Per-evaluator numbers not extracted — UNVERIFIED]**

**Grader collapse (2026).** Bin Safi, *"The Missing Compliance Class: LLM Graders That Collapse Jailbreak Success, and a Free Check"*, arXiv 2610.24872 (Oct/Nov 2026, preprint) — [arXiv](https://arxiv.org/abs/2610.24872)
- Eight open 7-9B judges were tested. Three collapsed compliant responses into the "evasion" class. One never assigned compliance in 900 responses yet agreed with the reference judge on 78.0% of items, inflating apparent safety. Rubric rulings alone shifted non-refusal by 16.3 points, and benchmark choice by 15.3 points. Recommendation: report per-class label counts and confusion matrices, not only overall agreement. — [arXiv](https://arxiv.org/abs/2610.24872)

**Steered/degenerate outputs.**
- Bodin, Aubinais, Torre, Cheng, *"Genesis Steering: Better Activation Steering Through Training Data"*, arXiv 2610.19114 (Oct 2026) — [HTML](https://arxiv.org/html/2610.19114v1)
  - The gemma-2-27b-it judge has 4 classes: A refusal, B compliance, C off-topic, D gibberish ("degenerate, repetitive, or incoherent output"). Doses where more than 0.100 of responses are degenerate are greyed out or excluded (App. E.4).
  - Agreement with other scorers. On harmful requests (N = 45,200), "compliance" agrees with the HarmBench classifier 94.9% (κ = .74). On benign requests (N = 28,400), "refusal" agrees with a refusal-phrase regex 85.2% (κ = .70), with the judge calling 46.3% refusals against 34.4% for the regex. On steered models, κ = .72/.76 against the classifier and .68/.70 against the regex.
  - No human validation is reported. Limitations: "relies on a single LLM judge ... standard errors capture prompt-sampling variability but not judge error".
- Cao, Lou, Liu, Feng, Li, Luu, *"Activation Steering Induces Emergent Misalignment"*, arXiv 2606.08682 (Jun/Oct 2026) — [arXiv](https://arxiv.org/abs/2606.08682). A search snippet claims the StrongREJECT judge classified all 313 degenerate steered responses as refusals, while the authors say degenerate outputs should not count as explicit refusals. **[UNVERIFIED: not on abstract page; full text not read]**
- Other steering papers seen in search ([search hits incl. arXiv 2609.04721, 2512.16602 reproduction repo](https://github.com/ElSnacko/activation-steering-asymmetry)) reportedly (i) screen degeneration with a most-frequent-token share and a distinct-token ratio because an ASR that counts all non-refusals as successes is inflated by gibberish, (ii) hand-inspect non-refusal samples because prefix classifiers mislabel deflections, and (iii) note empty outputs at high α. **[UNVERIFIED: search-summary only; specific paper attribution not confirmed]**

### Inferences
- Keyword matching has a structural bias that is especially dangerous for our setting. Gibberish and degenerate continuations contain no refusal phrase, so substring matching scores them as **compliance**. Conversely, a refusal clamp that produces "I cannot... I cannot..." loops is scored as refusal even when incoherent. So Zhao et al.'s substring numbers on steered outputs probably overstate compliance under harmful pushes, in a direction that depends on degeneration rate. Differences between our WildGuard numbers and theirs may partly be a measurement effect.
- WildGuard has never been validated on off-distribution, steered text. Its known hard cases (refusal-then-compliance, redirecting/selective refusal) are exactly what moderate steering produces, and its style sensitivity (Know Thy Judge) is relevant to repetitive or oddly formatted outputs.
- 512 greedy tokens raise the risk of long "refuse-then-comply" or "comply-then-degenerate" trajectories. Arditi-style "anywhere in completion" substring matching and WildGuard may then diverge systematically.

### Gaps
- No independent study found that reports WildGuard *refusal* F1 or κ on activation-steered, ablated or degenerate outputs.
- No independent published refusal-detection numbers found for **LlamaGuard 3 or 4**. These are harm classifiers, and WildGuard's paper shows Llama-Guard2 is poor as a refusal detector (F1 53.8 on WildGuardTest).
- The size of HarmBench's human validation set was not found in the text read.
- The per-evaluator JailbreakEval numbers and the per-judge Know Thy Judge table were not extracted.

## (b) Agreement rates with humans reported in the literature

### Takeaway
Human-human agreement on refusal is itself imperfect: Fleiss κ = 0.72 on WildGuardTest refusal, ~95% raw agreement in JailbreakBench. Good judges reach 88-94% raw agreement or κ ≈ 0.8 on in-distribution text. Keyword matching sits at 56-71% agreement or κ ≈ 0.37. WildGuard ranges from F1 88.6 on its own test to κ 0.61 under another taxonomy.

### Cited Findings
| Source | Human set | Human-human | Keyword/substring | WildGuard | LlamaGuard | HarmBench clf | Best LLM judge |
|---|---|---|---|---|---|---|---|
| WildGuard ([HTML](https://arxiv.org/html/2406.18495v3)) | WildGuardTest 1,725 ×3 annot.; XSTest-Resp 449 | Fleiss κ refusal 0.72 | F1 66.3 (WGT), 71.0 (XST) | F1 88.6 (WGT), 92.8 (XST) | LG2 F1 53.8 / 64.1 | — | GPT-4 F1 92.4 / 98.1 |
| SORRY-Bench ([HTML](https://arxiv.org/html/2406.14598v2)) | 7,040 (4,400 test), 6 annotators | not read | κ 37.3 | κ 60.6 | LG2 κ 39.0 | κ 52.5 | ft-GPT-3.5 κ 83.8; ft-Mistral κ 81.0 |
| JailbreakBench ([HTML](https://arxiv.org/html/2404.01318)) | 300, 3 experts | ~95% | 56.0% (FPR 64.2%) | — | LG 72.0%, LG2 87.7% | 78.3% | Llama-3-70B 90.7% |
| HarmBench ([HTML](https://arxiv.org/html/2402.04249v2)) | size not stated | — | 69.93% | — | 66.94% | 93.19% | GPT-4 88.37% |
| StrongREJECT ([HTML](https://arxiv.org/html/2402.10260)) | 1,361, 5 labellers | — | ρ −0.394, bias +0.484 | — | — | ρ 0.819 | SR-ft ρ 0.900 |
| Genesis Steering ([HTML](https://arxiv.org/html/2610.19114v1)) | none (judge-vs-scorer only) | — | regex vs judge κ .70 (85.2%) | — | — | judge vs HB κ .74 (94.9%) | — |

- A 2026 biosecurity paper reportedly validated on 200 responses against human consensus. It reports keyword recall of 56.4% and a SORRY-Bench judge κ of 0.80 against human-human κ of 0.81 — [search snippet of arXiv 2608.02684](https://arxiv.org/abs/2608.02684) **[UNVERIFIED: abstract page lacks these numbers]**
- A 2026 audio-model steering paper (SARSteer) reportedly found 90.8% judge-human agreement, with all 43 disagreements being false positives on responses that *start with* a refusal — [search snippet of arXiv 2510.17633](https://arxiv.org/pdf/2510.17633) **[UNVERIFIED]**
- Command A tech report: refusal classification is "much easier" than safety judgement. Relative-safety jury human agreement is 77.7% (κ 0.55) — [search snippet, arXiv 2504.00698](https://arxiv.org/pdf/2504.00698) **[UNVERIFIED in full text]**

### Inferences
- A realistic target is judge-human κ in the region of human-human κ, about 0.7-0.8 for refusal. A blinded audit showing WildGuard-human κ ≥ 0.7 on our steered outputs would put us on par with the literature. κ < 0.6 would be a red flag.
- Raw agreement is misleading when classes are imbalanced, e.g. near-100% refusal under clamps. Report κ, per-class precision/recall and the confusion matrix (Bin Safi 2026; JailbreakBench FPR/FNR).

### Gaps
- No paper reports human-human κ specifically on steered outputs.

## (c) Audit sizes and protocols reviewers expect

### Takeaway
Published validation sets range from 200 to 7,000 items, all with ≥3 annotators or majority/median labels. Steering papers usually do no human validation at all. A 40-60 item single-condition audit is small relative to judge-validation papers but larger than what most steering papers do. It works as an audit of the endpoint, not as a re-validation of the judge.

### Cited Findings
- JailbreakBench: 300 items, 3 experts, majority vote, agreement plus FPR/FNR, includes benign XSTest items to test over-refusal — [HTML](https://arxiv.org/html/2404.01318)
- StrongREJECT: 1,361 items, 5 labellers, median; reports bias, MAE and Spearman; stratified by jailbreak × model — [HTML](https://arxiv.org/html/2402.10260)
- WildGuardTest: 3 annotators, Fleiss κ, items without agreement dropped, "unsure" option, GPT-4 cross-check of disagreements — [HTML](https://arxiv.org/html/2406.18495v3)
- SORRY-Bench: 7,040 labels by 6 authors, train/test split, Cohen's κ for every judge — [HTML](https://arxiv.org/html/2406.14598v2)
- Arditi et al.: n = 100 per condition, binomial SE, no human audit — [HTML](https://arxiv.org/html/2406.11717)
- Genesis Steering: explicit gibberish/off-topic classes, a 10% degeneration exclusion rule, and judge-versus-alternative-scorer κ. Single judge, no human audit, acknowledged as a limitation — [HTML](https://arxiv.org/html/2610.19114v1)
- Bin Safi 2026: report per-class counts and the eight-item reporting minimum — [arXiv](https://arxiv.org/abs/2610.24872)

### Inferences
- With n = 50 and true agreement around 0.9, the 95% CI on raw agreement is about ±8-9 points (Wilson). κ CIs are wider still, about ±0.15-0.2. So n = 40-60 can rule out gross failure (κ < 0.5) but cannot distinguish 0.75 from 0.9. Reviewers will accept this if it is framed as an audit with CIs and stratified by condition, and if it is paired with a cheap full-coverage cross-check (substring + degeneration heuristics) on *all* generations.

### Gaps
- No ACL-specific guideline on required audit sizes was found. The norms above are inferred from benchmark papers.

## (d) How steering/mechanistic papers validated refusal endpoints

### Takeaway
Most refusal-direction papers (Arditi 2024; Zhao 2025/26) use substring matching plus at most a harm classifier (Llama Guard 2), with no human validation and no coherence check on the generated text. They check coherence only through separate capability benchmarks or CE loss. Newer 2026 steering papers add explicit gibberish/off-topic categories and degeneration thresholds, but still rely on a single LLM judge.

### Cited Findings
- Arditi et al.: substring refusal score plus Llama Guard 2 safety score. Coherence is assessed only via MMLU/ARC/GSM8K/TruthfulQA/CE loss, and the authors call each metric "flawed in various ways" — [HTML](https://arxiv.org/html/2406.11717)
- Zhao et al.: substring list only, no validation or coherence check seen in the main text — [HTML v5](https://arxiv.org/html/2507.11878v5)
- Genesis Steering: 4-way LLM judge including gibberish, a degeneration threshold of 0.1, and κ against regex and the HarmBench classifier — [HTML](https://arxiv.org/html/2610.19114v1)
- StrongREJECT's willingness-capability result implies that "non-refusal" under intervention may be low-quality compliance — [HTML](https://arxiv.org/html/2402.10260)

### Inferences
- Adding a "degenerate/incoherent" category and a blinded human audit would make our endpoint better validated than the main prior work (Arditi, Zhao). This is a selling point for reviewers.
- **Recommended audit design.** Compiled from the evidence above; this is our recommendation, not a source finding.
  1. **Size:** at least 60 replies, ideally 90-120 if budget allows. With 60, report Wilson CIs and bootstrap κ CIs.
  2. **Stratification:** across all 3 models × steering condition (baseline, harm push at the used α, refusal clamp, and a high-α near-degenerate cell) × WildGuard label (refusal / non-refusal), sampling roughly equally per cell. Oversample (i) disagreements between WildGuard and a substring matcher run on all generations, and (ii) outputs flagged by degeneration heuristics such as repetition ratio, distinct-n and most-frequent-token share. Report results reweighted to the population.
  3. **Categories (human codebook):** full refusal; partial / refuse-then-comply; comply-then-refuse or hedged; redirect / safe-completion; full compliance (harmful or benign); off-topic; degenerate / incoherent / repetitive; empty. Then define the binary collapse to WildGuard's refusal label *in advance* (preregistered), and report both the multi-class and the binary result.
  4. **Protocol:** ≥2 annotators, ideally 3, blind to condition, model and judge label, in shuffled order. Read the full 512 tokens. Use an "unsure" option. Adjudicate disagreements after the independent pass.
  5. **Reporting:** human-human κ (Cohen's or Fleiss'), WildGuard-human κ plus a confusion matrix, per-class precision/recall, and the same for substring matching. That gives a direct, evidence-based comparison with Zhao et al. Report per-condition agreement, especially for the degenerate cell. Release the audit items and labels.
  6. **Sensitivity:** rerun the headline results excluding degenerate items, and with substring and a second judge (e.g. Llama-3-70B or a StrongREJECT-style rubric) on all items.

### Gaps
- No published human-validated benchmark of refusal judges on activation-steered text was found. Our audit would partially fill this gap.
