# Harm recognition vs refusal in instruction-tuned LLMs: causal interaction, circuits, jailbreak mechanisms (2024-2026)

Scope note: excludes re-summary of already-known works (Zhao 2507.11878, Weng 2610.13078, Chu Findings-EMNLP 2026 / arXiv 2609.00051, Arditi 2406.11717, Wu 2603.05773, RefusalTrace, HARC 2607.00572). Claims (1)-(6) refer to our paper: (1) h-perp-r steering shifts downstream r beyond random; (2) clamping downstream r attenuates h's behavioural effect; (3) reverse coupling weak (<= .09); (4) Zhao-recipe h decodes harm near chance at fixed refusal yet couples; (5) CoCoNot non-compliance direction couples less; (6) downstream MLPs as shared amplifier of r.
Verification level: "verified" = title/authors/date read on arXiv abs page or ICML virtual page in this session; "snippet-only" = seen only in search-result snippets.

## Q1. Works that separate harm-recognition from refusal and test causation (incl. reverse direction)

### Takeaway
Several 2026 preprints now intervene on a harm signal and read out refusal, but none found here runs a matched forward (harm->r) vs reverse (r->harm) comparison with equal-norm random controls and downstream-r clamping; the closest are a roleplay-jailbreak "safety relay" restoration study and a prefill study where restoring the harm direction only partly re-engages refusal. Category-specific harm residuals that are orthogonal to a general harm direction still induce refusal in a category/model-dependent way, which bears directly on (1) and (4).

### Cited Findings
- **Chowdhury, Chang, Li — "The Safety Relay in Roleplay Jailbreaks: A Component-Resolved Causal Analysis of Harm Recognition and Refusal"**, arXiv 2608.30585 (v1 31 Aug 2026, v2 15 Oct 2026; "Preprint"). Verified. Matched harmful/benign requests under factorial roleplay wrappers (persona/scenario/task), 2 benchmarks, 3 model families; successful attacks keep the harmful-benign distinction at the request but its refusal-associated signal weakens where the answer begins ("safety-relay attenuation"); reversing selected roleplay-associated internal changes restores refusal. Relation: strongest overlap with (1)-(2) framing (harm recognised upstream, relayed to refusal downstream; restoration). It intervenes on roleplay-induced changes, not on an orthogonalised h, and no reverse test is described in the abstract. Supports our story; must be cited and contrasted (our design isolates h perp r and measures directionality). — [arXiv](https://arxiv.org/abs/2608.30585)
- **Alex Kwon — "Breaking Refusal in the First Half: A Mechanistic Study of the Prefill Jailbreak"**, arXiv 2607.14147 (14 Jul 2026). Verified. Under "Sure, here is" prefill a linear harm probe reads harm as strongly on flipped prompts as on refused ones while behavioural refusal drops to chance; restoring the harm direction only partially re-engages refusal; injecting the model's own refuse-state reverses the jailbreak in 74% of held-out cases; "no single direction or component cleanly controls refusal". Relation: supports (2) (refusal state is the proximal mediator — injecting it works better than restoring harm) and is consistent with harm->refusal coupling being partial. Its "harm probe intact while refusal fails" is a decoupling result that complements (4). — [arXiv](https://arxiv.org/abs/2607.14147)
- **Park, Jeong, Kim, Oh — "The Role of Fine-grained Harm Signals in LLM Safety"**, arXiv 2609.19366 (v3 4 Dec 2026), NeurIPS 2026 Workshop on Interpretability as a Science. Verified. Category residuals orthogonal to the general harmfulness direction (11 categories, 3 instruction-tuned LLMs); whether a residual encodes harmfulness varies by category; whether it induces refusal also varies (more model-dependent); category residuals increase downstream alignment with the general harmfulness representation. Relation: methodologically close to our "h orthogonalised to r then steered, read downstream" design but orthogonalises to general harm, not to r, and reads harm, not r. Supports (4)'s message that inducing refusal and encoding harmfulness dissociate across directions. Sufficiency only, no necessity/clamp. — [arXiv](https://arxiv.org/abs/2609.19366)
- **Rodríguez, Garofalo, Desmet, Rimmer — "Tool Mediation Alters Refusal Mechanisms in Large Language Models"**, arXiv 2609.35117 (28 Sep 2026). Verified. Harmfulness strongly encoded and shared between chat and tool-mediated inputs, but tool-mediated requests are refused only at higher perceived-harm level, and refusal breaks at lower intervention strengths. Relation: supports a "harm->refusal conversion" stage distinct from harm encoding (consistent with (1)/(6)); suggests our coupling gain may be context-dependent (chat vs tool). — [arXiv](https://arxiv.org/abs/2609.35117)
- **Zhang, Sun — "Differentiated Directional Intervention: A Framework for Evading LLM Safety Alignment"**, arXiv 2511.06852 (v4 24 Nov 2025), comment "AAAI-26-AIA". Verified. Decomposes refusal into a Harm Detection Direction and a Refusal Execution Direction; DBDI nullifies execution and steers detection at a critical layer, up to 97.88% ASR (e.g. Llama-2). Relation: attack-oriented; uses the same two-direction decomposition; the abstract does not establish causal ordering, so it does not pre-empt (1)-(3) but should be cited as prior two-direction intervention. — [arXiv](https://arxiv.org/abs/2511.06852)
- **Son, Kim, Kim, Kim — "A Unified Mechanistic Analysis of Knowledge- and Safety-Based Refusals"**, arXiv 2609.00760, EMNLP 2026 Main. Verified. 213 contrastive quadruples; knowledge- and safety-based refusals share a refusal direction with asymmetric overlap (safety signals transfer more to knowledge refusals than vice versa); "commit-then-specify" process. Relation: relevant to (5)-(6) — a shared refusal direction fed by different sources, and an asymmetric transfer that is analogous to our forward/reverse asymmetry (but between refusal types, not harm vs r). — [arXiv](https://arxiv.org/abs/2609.00760)
- **Khindkar, Povarova — "Refusal Register is Causally Steerable: Decomposing the Refusal Direction into Category-Aligned Components in Gemma-2-9B-IT"**, arXiv 2611.20405 (16 Nov 2026; repo URL mentions icml-2026, venue not confirmed). Verified. Two non-parallel layer-20 directions (harmful-content vs neutral; self-reference vs neutral); asymmetric causal effects, with a random-direction control. Relation: same model (Gemma-2-9B-it) and random-direction controls; touches (4) (a "harm" direction carrying refusal vocabulary, not only detection). — [arXiv](https://arxiv.org/abs/2611.20405)
- **Yeo, Prakash, Neo, Lee, Cambria, Satapathy — "Understanding Refusal in Language Models with Sparse Autoencoders"**, arXiv 2505.23556 (29 May 2025). Verified (abstract). SAE latents that causally influence refusal in two chat models; studies upstream-downstream latent relationships and jailbreak mechanisms. Relation: an earlier feature-level upstream(harm)->downstream(refusal) account; the abstract does not specify a reverse test. Check full text for whether upstream harm features are shown to drive refusal features (would partially pre-empt (1)). — [arXiv](https://arxiv.org/abs/2505.23556)
- Zhao et al. themselves report that reverse-refusal steering produces affirmative tokens ("Certainly") rather than flipping the harm judgement, and harm steering does not always cause refusal — [arXiv HTML](https://arxiv.org/html/2507.11878v1). (Known; listed only because it is the baseline for (3).)
- "Harmfulness Directions in OLMo" (LessWrong post, not peer reviewed): positive harm steering drives refusal near-total while negative steering only modestly lowers refusal — a sign asymmetry, not a forward/reverse asymmetry. — [LessWrong](https://www.lesswrong.com/posts/nKfmimhTKCsDM2Hwh/harmfulness-directions-in-olmo-1)
- Snippet-only: "Over-Refusal and Representation Subspaces: A Mechanistic Analysis of Task-Conditioned Refusal in Aligned LLMs", arXiv 2603.27518 — reverse refusal steering cuts harmful-refusal rate 68%->20% with benign refusals unchanged (authors not verified). — [arXiv PDF](https://arxiv.org/pdf/2603.27518)
- Snippet-only: "Beyond I'm Sorry, I Can't: Dissecting Large Language Model Refusal", arXiv 2509.09708 (not opened). — [arXiv PDF](https://arxiv.org/pdf/2509.09708)

### Inferences
- No verified paper reports a quantified reverse/forward share or clamps downstream r while steering harm; (2)+(3) appear novel as a combination. The Safety Relay paper (2608.30585) is the main novelty threat to the narrative of (1)-(2) and should be discussed explicitly.
- Park et al. (2609.19366) and Khindkar & Povarova (2611.20405) independently support (4): a direction's ability to induce refusal is not evidence for its harm semantics.
- Son et al. (2609.00760) and Rodríguez et al. (2609.35117) support (5)/(6): one shared refusal pathway, multiple sources, source-dependent conversion gain.

### Gaps
- Full texts of 2608.30585, 2505.23556, 2511.06852 not read; whether any contains a reverse experiment or equal-norm random control is unverified.
- 2603.27518 and 2509.09708 authors/details unverified.

## Q2. Safety-circuit tracing (detection heads -> refusal heads/MLPs; path/attribution patching; mediation; restoration)

### Takeaway
Beyond Chu et al. and Weng et al., 2026 circuit papers converge on a sparse "gate -> amplifier" routing from policy detection to refusal, with later components amplifying a refusal-directed signal — directly parallel to (6).

### Cited Findings
- **Gregory N. Frank — "How Alignment Routes: Localizing, Scaling, and Controlling Policy Circuits in Language Models"**, arXiv 2604.04385 (v6 20 Oct 2026), ICML 2026 Mechanistic Interpretability Workshop. Verified. Qwen3-8B, Phi-4-mini, Gemma-2-2B: intermediate-layer "gate" initiates routing, later "amplifier" heads strengthen a refusal-directed signal; gate has <1% direct logit attribution; activation interchange and gate->amplifier knockout. Relation: strongly supports (6) (downstream amplification of refusal signal) but locates amplification in attention heads, whereas we find MLPs; worth citing as a convergent/contrasting result. Also a warning that DLA misses upstream triggers — supports our use of downstream-r readouts. — [arXiv](https://arxiv.org/abs/2604.04385)
- **Yin, Han, Li — "Robust Harmful Features Under Jailbreak Attacks: Mechanistic Evidence from Attention Head Specialization in Large Language Models"**, ICML 2026 Oral; OpenReview id LTF6LtBo0E. Verified (ICML virtual page). Jailbreaks selectively suppress early "Adversarially Compromised Heads" while mid-layer "Safety-Aligned Heads" stay active; ablating a few compromised heads yields jailbreak-like behaviour; reading persistent activations gives robust detection. Relation: supports separation of harm recognition (persists) from refusal (suppressed); head-level, no forward/reverse comparison. — [ICML](https://icml.cc/virtual/2026/oral/71105); [OpenReview](https://openreview.net/forum?id=LTF6LtBo0E)
- **Yu, Huang, Yuan, Li, Wang, Jiang — "SafeEvo: Deciphering the Safety Alignment Mechanism and Evolution in Language Models"**, arXiv 2610.09600 (7 Oct 2026). Verified. Base models contain weak refusal circuits; ablation removes refusal; circuits evolve across alignment checkpoints; SCA restricts updates to refusal circuits. Relation: tangential; relevant only to whether the r pathway predates instruction tuning. — [arXiv](https://arxiv.org/abs/2610.09600)

### Inferences
- The field's consensus picture (detection upstream, sparse routing, downstream amplification) matches (1)/(6); our contribution is a directional, magnitude-controlled test (equal-norm random, reverse share) rather than component discovery.

### Gaps
- Did not search Semantic Scholar citation lists systematically; additional circuit papers (attribution patching on refusal) may exist.

## Q3. Jailbreak mechanisms: recognise harm but do not refuse

### Takeaway
Multiple 2026 works confirm "harm representation intact, refusal suppressed" for prefill, roleplay and template jailbreaks; older 2024 work found the harmfulness-suppression/ASR link inconsistent.

### Cited Findings
- Prefill: harm probe intact, refusal fails in first half of the response; base-model control suggests mostly generic autoregressive conditioning — [arXiv 2607.14147](https://arxiv.org/abs/2607.14147)
- Roleplay: harm distinction kept at request, refusal-associated signal attenuated at answer start — [arXiv 2608.30585](https://arxiv.org/abs/2608.30585)
- Template jailbreaks: mid-layer safety heads robust, early heads suppressed — [ICML 2026 Oral](https://icml.cc/virtual/2026/oral/71105)
- Ball et al. 2024, "Understanding Jailbreak Success: A Study of Latent Space Dynamics in Large Language Models" (arXiv 2406.09289): suppression magnitude varies by jailbreak and model with no clear mapping between harmfulness suppression and ASR (authors not re-verified this session). — [arXiv](https://arxiv.org/html/2406.09289v2)
- Snippet-only: "Understanding and Defending VLM Jailbreaks via Jailbreak-Related Representation Shift", arXiv 2603.17372 — "recognize-but-fail-to-refuse" hypothesis in VLMs. — [arXiv PDF](https://arxiv.org/pdf/2603.17372)

### Inferences
- These support the premise that harm recognition and refusal are separable and that the harm->r link is the vulnerable stage; our (2) gives a direct causal test of that link.

### Gaps
- No verified jailbreak paper measures the r->harm direction.

## Q4. RefusalTrace (ICLR 2027) verification

### Takeaway
Could not verify. Searches for "RefusalTrace" (exact phrase) and ICLR 2027 OpenReview refusal submissions returned nothing matching; only unrelated software identifiers.

### Cited Findings
- Exact-phrase search returned only unrelated code (e.g. a `RefusalTrace` struct in the ruvllm Rust crate) — [docs.rs](https://docs.rs/ruvllm/latest/ruvllm/all.html)
- Possibly related, not confirmed as RefusalTrace: "Tracing the Dynamics of Refusal: Exploiting Latent Refusal Trajectories for Robust Jailbreak Detection", ICML 2026 poster, arXiv 2605.02958 (snippet-only). — [ICML](https://icml.cc/virtual/2026/poster/65432)

### Inferences
- Title/authors/claims of RefusalTrace remain UNVERIFIED; do not cite its specifics until the OpenReview page is located directly (double-blind ICLR 2027 submissions may be indexed poorly by web search).

### Gaps
- OpenReview ICLR 2027 not searched via API.

## Q5. Who cites Zhao 2507.11878 and does something close to forward/reverse?

### Takeaway
Citing/adjacent works found (HARC 2607.00572, Park et al. 2609.19366, Safety Relay 2608.30585, Kwon 2607.14147, Khindkar & Povarova 2611.20405) extend harm/refusal separation, but none verified runs a symmetric forward-vs-reverse causal comparison.

### Cited Findings
- HARC (known) explicitly "couples harmfulness and refusal directions" — [arXiv PDF](https://arxiv.org/pdf/2607.00572)
- Park et al. build on a general-harmfulness direction (Zhao-style) and steer orthogonal residuals — [arXiv](https://arxiv.org/abs/2609.19366)
- Snippet indicates "SpecCloak" (arXiv 2610.17907) cites Zhao for refusal-suppression-not-harm-reversal — [arXiv PDF](https://arxiv.org/pdf/2610.17907)

### Inferences
- Our reverse-share measurement and the "steering refusal does not validate semantics" control (4) appear unoccupied in the verified literature.

### Gaps
- Semantic Scholar citation graph for 2507.11878 and 2406.11717 not enumerated; citation status of several papers above inferred from content, not confirmed reference lists.
