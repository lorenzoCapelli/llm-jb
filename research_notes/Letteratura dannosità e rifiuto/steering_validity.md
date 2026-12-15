# Steering validity: does a steering effect show what a direction means? (2023-2026 literature)

Scope: critiques of activation steering and causal interventions as evidence for a direction's semantics. Covers interpretability illusions, causal abstraction, reliability, dose and non-linearity, probe vs steering mismatch, and random-direction controls. Written for the ACL 2027 harm-vs-refusal paper, claims (4) and (6).
Compiled 2026-12-11.

**Verification legend**
- [V] = title, authors and venue checked on a primary page (arXiv abstract page, ACL Anthology, PMLR, or the ICLR/ICML/NeurIPS virtual site) during this session.
- [V-s] = checked only through search-result metadata that points at primary pages (arXiv, PMLR, conference sites); the full text was not opened.
- [M] = recalled from memory and NOT re-verified this session. Check before citing.

---

## Q1. Interpretability illusions, causal abstraction, DAS, and activation-patching best practice (methodological standards)

### Takeaway
A causal effect from patching or steering along a subspace can come from a route other than the hypothesised variable. Examples are dormant parallel pathways (Makelov et al.) and arbitrary alignment maps (Sutter et al.). Causal-abstraction work therefore requires interchange interventions with constrained (linear) maps, plus explicit baselines. This directly pre-empts the inference "steering along d yields refusal, so d encodes harm."

### Cited Findings
- **Makelov, Lange & Nanda, "Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching", ICLR 2024 (arXiv 2311.17030)** [V-s]
  - Finding: patching a subspace can produce the intended end-to-end behavioural effect by activating a *dormant parallel pathway*, using a component that is causally disconnected from the output. They demonstrate this on IOI and on factual recall, and link it to rank-1 fact editing.
  - Relevance to claim (4): this is the closest pre-emption. A direction can produce the "right" causal effect without being the representation of the variable. Our Zhao-recipe direction decodes harm near chance yet reproduces the coupling pattern, which is a concrete steering-side instance of this illusion. — [ICLR 2024 poster](https://iclr.cc/virtual/2024/poster/19100); [arXiv](https://arxiv.org/abs/2311.17030)
- **Wu, Geiger, Huang, Arora, Icard, Potts & Goodman, "A Reply to Makelov et al. (2023)'s 'Interpretability Illusion' Arguments", arXiv 2401.12631 (2024)** [M]
  - Argues that the illusion cases are still valid causal-abstraction findings, provided they are evaluated on held-out generalisation.
  - Cite this alongside Makelov, for balance. — [arXiv](https://arxiv.org/abs/2401.12631)
- **Geiger, Wu, Potts, Icard & Goodman, "Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations" (DAS), CLeaR 2024 (arXiv 2303.02536)** [M]
  - Learns a rotation and tests it with interchange interventions. This is the standard for claiming that a subspace *represents* a high-level variable, as opposed to merely affecting the output. — [arXiv](https://arxiv.org/abs/2303.02536)
- **Geiger et al., "Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability", JMLR 2025 (arXiv 2301.04709)** [M]
  - Formal framework. Under it, a direction "means" a variable only if interchange interventions on it match the counterfactual behaviour of the high-level model. — [arXiv](https://arxiv.org/abs/2301.04709)
- **Sutter, Minder, Hofmann & Pimentel, "The Non-Linear Representation Dilemma: Is Causal Abstraction Enough for Mechanistic Interpretability?", NeurIPS 2025 Spotlight (arXiv 2507.08802)** [V-s]
  - With unrestricted alignment maps, any network can be mapped to any algorithm. Randomly initialised LMs reached 100% interchange-intervention accuracy on IOI.
  - Consequence: causal-intervention success is vacuous without assumptions about how information is encoded.
  - Relevance to claim (4): a successful intervention does not by itself identify semantics. — [arXiv](https://arxiv.org/abs/2507.08802); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/117348)
- **Zhang & Nanda, "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods", ICLR 2024 (arXiv 2309.16042)** [M]
  - Shows that conclusions are sensitive to the corruption method (Gaussian noise vs symmetric token replacement) and to the metric (logit difference vs probability). Recommends in-distribution corruptions, because noise produces off-distribution activations.
  - Relevance to our dose and random-norm design: these are standards we should meet and cite. — [arXiv](https://arxiv.org/abs/2309.16042)
- **Heimersheim & Nanda, "How to use and interpret activation patching", arXiv 2404.15255 (2024)** [M]
  - Practitioner guidance: denoising vs noising, the choice of metric, and the caution that patching results show sufficiency or necessity in a specific setting, not "what a component represents." — [arXiv](https://arxiv.org/abs/2404.15255)
- **Hase, Bansal, Kim & Ghandeharioun, "Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models", NeurIPS 2023 (arXiv 2301.04213)** [M]
  - Where causal tracing localises a fact does not predict where editing succeeds.
  - This is an analogue, in a different domain, of "where it's decodable ≠ where intervening works." — [arXiv](https://arxiv.org/abs/2301.04213)

### Inferences
- Claim (4) is best framed as a *steering-side interpretability illusion* in the sense of Makelov et al.: behavioural efficacy is necessary but not sufficient for semantic identification.
- Sutter et al. give a theoretical reason why a near-chance-decoding direction can still be "causally successful."
- To meet the causal-abstraction standard, the paper should state the *counterfactual* test it uses. That is, does steering h⊥r make the model treat a harmless prompt *as harmful* (an interchange-style test, as in Zhao et al.), or only refuse? Without such a test, an efficacy-only claim is exactly what this literature warns against.

### Gaps
- Not re-verified this session: the Wu et al. reply, DAS, the JMLR causal-abstraction paper, Zhang & Nanda, Heimersheim & Nanda, and Hase et al. These are well known, but the venue and year should be checked before citing.
- No paper found that applies DAS or interchange interventions specifically to a *harmfulness* variable in chat LLMs.

---

## Q2. Steering reliability and validity: generalisation, unreliability, and benchmarks showing steering-vs-detection gaps

### Takeaway
Steering effects vary a lot across inputs, prompt construction, models and behaviours. AxBench shows that the best methods for *detection* and the best for *steering* are not the same. Steering efficacy is therefore a noisy, method-dependent measurement, not a clean readout of a direction's content.

### Cited Findings
- **Tan, Chanin, Lynch, Kanoulas, Paige, Garriga-Alonso & Kirk, "Analysing the Generalisation and Reliability of Steering Vectors", NeurIPS 2024 (arXiv 2407.12404)** [V-s]
  - Steerability varies substantially across inputs and is often driven by spurious biases. Steering vectors can be brittle under reasonable prompt changes out of distribution. — [arXiv](https://arxiv.org/abs/2407.12404); [NeurIPS 2024](https://neurips.cc/virtual/2024/poster/93224)
- **Braun, Eickhoff, Krueger, Bahrainian & Krasheninnikov, "Understanding (Un)Reliability of Steering Vectors in Language Models", arXiv 2505.22637; ICLR 2025 workshops (Foundation Models in the Wild; Bi-Align)** [V-s]
  - Setup: contrastive activation addition (CAA) on 36 datasets with Llama-2-7B-chat.
  - Results:
    - Different prompt types yield vectors that point in different directions, yet all steer with net-positive effect. This directly supports point (c): distinct directions, similar steering effect.
    - The effect sometimes reverses on individual samples.
    - Steering is unreliable when the target behaviour lacks a coherent direction. Higher cosine similarity among training activation differences predicts better steering. — [arXiv](https://arxiv.org/abs/2505.22637); [ICLR 2025 workshop](https://iclr.cc/virtual/2025/33377)
  - Follow-up: Braun, master's thesis, "Understanding Unreliability of Steering Vectors in Language Models: Geometric Predictors and the Limits of Linear Approximations", arXiv 2602.17881 [V-s, title from search only]. — [arXiv](https://arxiv.org/abs/2602.17881)
- **Da Silva, Sethuraman, Rajagopal, Hajishirzi & Kumar, "Steering off Course: Reliability Challenges in Steering Language Models", ACL 2025 (long), arXiv 2504.04635** [V-s]
  - Tests DoLa, function vectors and task vectors on up to 36 models (14 families, 1.5B-70B).
  - Many models show no gain and some degrade. The authors argue that the methods' underlying assumptions are flawed.
  - Relevance: cross-model reproducibility is a standard to meet. Our three-model replication is a strength. — [ACL Anthology](https://aclanthology.org/2025.acl-long.974); [arXiv](https://arxiv.org/abs/2504.04635)
- **Wu, Arora, Geiger, Wang, Huang, Jurafsky, Manning & Potts, "AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders", ICML 2025, PMLR 267:67035-67080 (arXiv 2501.17148)** [V-s]
  - Evaluates concept *detection* and *steering* on Gemma-2-2B/9B.
  - For detection, representation methods such as difference-in-means are best. For steering, prompting beats all representation methods, and SAEs are not competitive on either task.
  - Relevance: detection quality and steering quality dissociate across methods. — [PMLR](https://proceedings.mlr.press/v267/wu25a.html); [arXiv](https://arxiv.org/abs/2501.17148)
  - Pushback: Jørgensen & Hansen, arXiv 2605.31183 (2026), "Steering LLMs? Actually, Sparse Autoencoders can outperform simple baselines", argue that SAEs steer better with better feature labelling, though they still fall short of prompting [V-s; authors' first names not checked]. — [arXiv](https://arxiv.org/abs/2605.31183)
- **Bas & Novak, "What Can We Actually Steer? A Multi-Behavior Study of Activation Control", arXiv 2511.18284 (v2 Jan 2026, preprint, no venue)** [V]
  - Covers 50 behaviours.
  - Findings:
    - Efficacy depends heavily on behaviour type.
    - Vector-separation metrics do not predict steering success.
    - Trait expression follows an **inverted-U** in steering coefficient.
  - Relevance: the efficacy of a separation or decoding metric does not predict steering. Also relevant to claim (6) on non-linear dose. — [arXiv](https://arxiv.org/abs/2511.18284)

### Inferences
- Several independent lines show that the "decodability or separation" of a direction and its "steering efficacy" are only loosely coupled: AxBench, Bas & Novak, and Braun et al. Claim (4) shows the dissociation in the strong direction: near-chance decoding, full steering efficacy, in a safety setting, on three models.
- Braun et al.'s finding that *different-direction vectors steer comparably* is a direct precedent for (c).

### Gaps
- Tan et al. and AxBench details come from search metadata and memory; their numbers were not re-read.

---

## Q3. Distinct or random directions inducing (or removing) refusal; refusal as a low-dimensional "knob"

### Takeaway
Recent refusal-geometry work shows that many distinct directions (cones, multiple independent directions) control refusal with nearly identical trade-offs. Random-direction steering alone measurably shifts refusal behaviour. Together these make equal-norm random controls mandatory, and they imply that "direction X drives refusal" has low identifying power for X's semantics.

### Cited Findings
- **Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee & Nanda, "Refusal in Language Models Is Mediated by a Single Direction", NeurIPS 2024 (arXiv 2406.11717)** [V-s; author list from memory, M]
  - Ablating one direction removes refusal, and adding it induces refusal on harmless prompts. This is the baseline r. — [arXiv](https://arxiv.org/abs/2406.11717)
- **Wollschläger, Elstner, Geisler, Cohen-Addad, Günnemann & Gasteiger, "The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence", ICML 2025, PMLR 267 (arXiv 2502.17420)** [V-s]
  - Findings:
    - Multiple independent refusal directions, and polyhedral *concept cones* of dimension up to 5 in which every direction mediates refusal.
    - Orthogonality does not imply independence under intervention. They propose a "representational independence" criterion covering linear and non-linear cross-layer dependence.
  - Relevance:
    - (c): many distinct directions produce the same refusal effect.
    - Our h⊥r construction: orthogonality to r is not enough to rule out downstream dependence on r. This is consistent with our finding that h⊥r acts *through* downstream r, and with the clamping result. — [PMLR](https://proceedings.mlr.press/v267/wollschlager25a.html); [arXiv](https://arxiv.org/abs/2502.17420)
- **Joad et al. (QCRI, HBKU), "There Is More to Refusal in Large Language Models than a Single Direction", arXiv 2602.02132 (Feb 2026)** [V-s; full author list not verified]
  - Linear steering along *any* refusal-related direction gives nearly identical refusal / over-refusal trade-offs, acting as a shared one-dimensional control knob. The directions differ in *how* the model refuses, not *whether* it does.
  - Relevance: strong support for (c) and claim (4). Distinct directions converge on the same behavioural axis, so the steering effect cannot discriminate between them. — [arXiv](https://arxiv.org/abs/2602.02132)
- **Korznikov et al., "The Rogue Scalpel: Activation Steering Compromises LLM Safety", arXiv 2509.22067; ICLR 2026 (per conference site)** [V-s]
  - Steering in a *random* direction raises harmful compliance from 0% to 2-27% (v1). v2 reports 1-13% for random noise.
  - SAE-feature steering adds only about 1-4 points over random steering.
  - Tested on Llama-3, Qwen2.5 and Falcon-3.
  - Relevance: random directions of sufficient norm measurably perturb refusal, so equal-norm random baselines are required. Our "beyond equal-norm random" result is the standard this paper implies. Note the sign: here random steering *reduces* refusal. This is evidence that random perturbations move refusal behaviour at all, not that they specifically induce refusal. — [arXiv](https://arxiv.org/abs/2509.22067); [ICLR 2026](https://www.iclr.cc/virtual/2026/10019314)
  - Secondary [LessWrong, flag: non-peer-reviewed]: notes that the effect is not explained by random vectors correlating with r. — [LessWrong](https://www.lesswrong.com/posts/MWTQoa4Xo2AGyZiXe/rogue-scalpel-activation-steering-breaks-refusal-even-with)
- **Zhao, Huang, Wu, Bau & Shi, "LLMs Encode Harmfulness and Refusal Separately", NeurIPS 2025 (arXiv 2507.11878)** [V-s]
  - Findings:
    - Harmfulness is encoded at the last instruction token, refusal at post-instruction tokens.
    - Steering along the harm direction makes a harmless prompt be *judged* harmful (a reversed-judgment test), whereas refusal steering does not change that judgment.
    - Jailbreaks suppress refusal without changing the harm representation.
  - This is the "Zhao recipe." Relevance: our claim (4) contests whether its direction actually encodes harm under a fixed-refusal decoding test. Note that Zhao et al. already use a judgment-reversal test, not only refusal induction, so our critique should engage with that test explicitly. — [arXiv](https://arxiv.org/abs/2507.11878); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/115056)

### Inferences
- The "refusal as a shared 1-D knob" picture (Joad et al.) plus concept cones (Wollschläger et al.) predicts what we observe: different source directions all funnel into downstream r.
- That is evidence for claim (6) (downstream MLPs amplify r whatever its source). It is also why steering-induced refusal is weak evidence for source semantics (claim 4).
- [HYPOTHESIS] The "refusal as default response to off-distribution inputs" framing is not directly established in the papers found. Rogue Scalpel shows the opposite sign for random noise (it breaks refusal), so it should not be cited for "any large perturbation triggers refusal."

### Gaps
- No primary paper was found that shows random directions *induce* refusal on harmless prompts at large norm. It needs a targeted search, or should be stated as our own measurement.
- Not verified: Lee & Heimersheim, "Investigating Sensitive Directions in GPT-2: An Improved Baseline and Comparative Analysis of SAEs" (2024). [M] I recall it shows that random-direction baselines need careful norm and distribution matching, but this needs checking.
- Not verified: Siu et al., "COSMIC: Generalized Refusal Direction Identification in LLM Activations" (ACL Findings 2025?). [M]

---

## Q4. Non-linear dose response, saturation, and off-manifold activations (claim 6)

### Takeaway
The steering-strength response is theoretically and empirically non-monotonic: inverted-U curves, plateaus, and sharp boundaries between stable regions. Large-α effects therefore partly reflect off-manifold or regime-switching dynamics, not a linear readout of the direction. This supports reporting full dose curves and treating α = 8σ results as a different regime.

### Cited Findings
- **Taimeskhanov, Vaiter & Garreau, "Towards Understanding Steering Strength", ICML 2026 (arXiv 2602.02712, v2 Jul 2026)** [V]
  - Described by the authors as the first theoretical analysis of steering *magnitude*.
  - Derives qualitative laws for next-token probability, concept presence and cross-entropy as functions of strength. Finds non-monotonic effects, confirmed on 11 LMs.
  - Relevance: the primary citation for claim (6)'s non-linearity at large dose. — [arXiv](https://arxiv.org/abs/2602.02712)
- **Bas & Novak, arXiv 2511.18284 (preprint)** [V]: inverted-U dependence of trait expression on coefficient (see Q2). — [arXiv](https://arxiv.org/abs/2511.18284)
- **Janiak, Karwowski, Mangat, Giglemiani, Petrova & Heimersheim, "Characterizing stable regions in the residual stream of LLMs", NeurIPS 2024 SciForDL workshop (arXiv 2409.17113)** [V-s]
  - Interpolating residual activations shows *stable regions*: output is insensitive inside them and changes sharply at their boundaries.
  - These regions are absent at random initialisation, and their boundaries sharpen with training and scale (0.5B-7B). The authors call the results preliminary.
  - Relevance: a mechanism for threshold-like dose responses and for why small random perturbations do nothing while larger ones flip behaviour. — [arXiv](https://arxiv.org/abs/2409.17113)
- **Zhang & Nanda (ICLR 2024)** [M]: Gaussian-noise corruption creates off-distribution activations that distort conclusions. This is the standard for matching perturbations to the data distribution (see Q1). — [arXiv](https://arxiv.org/abs/2309.16042)
- **Engels, Michaud, Liao, Gurnee & Tegmark, "Not All Language Model Features Are One-Dimensionally Linear", ICLR 2025 (arXiv 2405.14860)** [M]
  - Finds irreducible multi-dimensional (circular) features. This is a critique of a purely 1-D linear-direction reading. — [arXiv](https://arxiv.org/abs/2405.14860)
- **Park, Choe & Veitch, "The Linear Representation Hypothesis and the Geometry of Large Language Models", ICML 2024 (arXiv 2311.03658)** [M]
  - Formalises the linear representation hypothesis (LRH) and shows that the "right" inner product (causal inner product) matters. Euclidean orthogonality, as in our h⊥r construction, is not canonical. — [arXiv](https://arxiv.org/abs/2311.03658)

### Inferences
- Claim (6) fits a convergent literature:
  - steering is non-monotonic in strength (Taimeskhanov et al.; Bas & Novak);
  - residual space has plateau and boundary structure (Janiak et al.);
  - perturbations can leave the data manifold (Zhang & Nanda).
- Recommendation: report full α sweeps with equal-norm random controls *at each α*. Also report a norm or off-manifold diagnostic, such as the activation norm or a reconstruction or perplexity proxy, at α = 8σ.
- Park et al. imply a robustness check: does h⊥r stay ⊥ under a whitened or causal inner product? [HYPOTHESIS that this matters for our coupling result.]

### Gaps
- No refusal-specific dose-response paper was found. Rogue Scalpel varies the coefficient, but I did not read its dose curves.
- Engels et al. and Park et al. were not re-verified this session.

---

## Q5. Probe direction ≠ causal direction ("decoding is not using")

### Takeaway
2023-2026 work consistently finds that the best *decoding* direction is not the best *steering* direction. Under the covariance relation, discriminative probes and mean-difference directions are different objects, and unregularised probes favour intervention-unfaithful features. Our claim (4) is the mirror image: a *steering-effective* direction need not be *decoding-valid*. Both directions of dissociation are now documented.

### Cited Findings
- **Sadeghi & Becker, "Do Probing and Steering Favor the Same Directions Within and Across Language Models?", UniReps workshop @ NeurIPS 2026 (arXiv 2611.19499, 14 Nov 2026)** [V]
  - Sweeps a family of directions from covariance-adjusted discriminant to mean difference, on three instruction-tuned models.
  - The best probe is not the best steering direction for truthfulness and sentiment. Steering favours directions near the mean difference in 59 of 60 layer-model-concept cases.
  - Relevance: direct, very recent support for claims (4) and (c). — [arXiv](https://arxiv.org/abs/2611.19499)
- **Emneby, Yocum & Allen, "Pretty Linear Liars: Unregularized Probes Favor Intervention-Unfaithful Features", InterpScience workshop @ NeurIPS 2026 (arXiv 2611.20371, 16 Nov 2026)** [V]
  - Unregularised least-squares probes amplify low-variance, spuriously correlated directions. Intervention faithfulness is inverted-U in ridge strength, and at its optimum the probe resembles directions learned by optimising intervention outcomes, benchmarked against DAS. Shown on a toy transformer and Llama-2-7B.
  - Relevance: decodability and causal use dissociate; intervention faithfulness is proposed as the right test. — [arXiv](https://arxiv.org/abs/2611.20371)
- **"Detection Without Correction: A Robust Asymmetry in Activation-Based Hallucination Probing", arXiv 2604.13068 (2026)** [V-s; authors and venue not verified]
  - Probe-direction steering failed across all 7 models tested. — [arXiv](https://arxiv.org/abs/2604.13068)
- **"Linear Probes Detect Task Format, Not Reasoning Mode in Language Model Hidden States", arXiv 2606.02907 (2026)** [V-s; authors and venue not verified]
  - The targeted steering vector was not significantly better than random perturbations. This illustrates the need for a random-direction control. — [arXiv](https://arxiv.org/abs/2606.02907)
- **"Post-Hoc Reasoning in Chain of Thought: Decoding and Steering Pre-Committed Answers", arXiv 2603.01437 (2026)** [V-s; authors not verified]
  - Counterexample: probe steering beat orthogonal vectors in all cases. Agreement between decoding and steering does occur. — [arXiv](https://arxiv.org/abs/2603.01437)
- **Marks & Tegmark, "The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets", COLM 2024 (arXiv 2310.06824)** [M]
  - Mass-mean probe directions are more causally implicated, under intervention, than logistic-regression probe directions of similar accuracy.
  - This is a classic demonstration that decoding accuracy and causal efficacy diverge. — [arXiv](https://arxiv.org/abs/2310.06824)
- **Belinkov, "Probing Classifiers: Promises, Shortcomings, and Advances", Computational Linguistics 2022**; **Elazar et al., "Amnesic Probing", TACL 2021** [M, pre-2023 background]
  - Foundational "decodable ≠ used" arguments.

### Inferences
- The literature mostly documents *probe-good, steer-bad* (the probe captures a correlate). Claim (4) documents the converse, *steer-good, probe-bad*, in a safety domain. That appears less commonly reported and is a novelty point. [INTERPRETATION; the search was not exhaustive.]
- Sadeghi & Becker's covariance argument gives a mechanism. A Zhao-style mean-difference direction can carry high-variance, refusal-correlated components that steer well but do not separate harm at fixed refusal.

### Gaps
- The three 2026 arXiv items marked [V-s] above (2604.13068, 2606.02907, 2603.01437) need their author lists checked on arXiv before citing.
- Not found: any work that specifically tests harm directions with fixed-refusal decoding, as our AUROC analysis does.
