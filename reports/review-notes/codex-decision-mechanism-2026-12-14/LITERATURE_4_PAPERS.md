# Four closest papers to the "perception -> risk evaluation -> decision" question (read 2026-12-14)

Read by web-fetch subagents; full text unless noted. Question checked for each: do they locate and causally test an
intermediate stage that combines WHICH content is harmful with WHICH action is requested?

| Paper | Models / data | Methods | Intermediate stage? | Action varied with content fixed? |
|---|---|---|---|---|
| Reblitz-Richardson, "Refusal Reads Only a Slice of What the Model Knows" (arXiv 2609.14759, preprint, Sep 2026; appendices only summarised) | OLMo-3-7B (causal anchor), Llama-3.1-8B, Qwen2.5-7B, GPT-OSS-20B; 42 request-twins; moral datasets | interchange patching of a "control-token bottleneck" (8-15 dims, token before assistant header), per-head/MLP write attribution, rank sweep | No: harm percept and decision located; no binding stage. ~76% of refusal's causal twin input lies outside the rank-16 moral basis; harm ceiling .25 | No |
| Frank, "Detection Is Cheap, Routing Is Learned" (arXiv 2603.18280, preprint v4 Oct 2026) | 9 open models, mostly political censorship (CCP topics); harmful requests only to build a refusal direction | probes, direction ablation, cross-model directions | Detect -> route -> generate framework, explicitly "not a directly observed circuit map"; routing inferred, not located; patching listed as future work | No |
| Park, Jeong, Kim, Oh, "The Role of Fine-grained Harm Signals in LLM Safety" (arXiv 2609.19366, NeurIPS 2026 workshop) | Gemma-2-9B-it, Llama-3-8B-Instruct, Qwen2.5-7B (our three); CatQA 11 categories; topic-matched intent pairs | shared harm vector + category residuals, steering, downstream alignment | No ("shared general harm is insufficient to fully explain safety behavior"); no patching/interchange | No |
| Maskey, Dras, Naseem, "Over-Refusal and Representation Subspaces" (arXiv 2603.27518, EMNLP 2026) | Llama-3.1-8B (Qwen1.5 geometry only); content quoted inside sentiment/translate/crypt/RAG/rephrase frames; 48 over-refusal prompts | diff-in-means, probes, global ablation, single-head patching (5 pairs/head, no head >= 50% flips) | Descriptive three-phase geometry (task early, within-task perturbation mid, distributed late commit); no causal test of task x content combination | Task frame varies, but no quote-vs-request factorial, no two-payload selection |

Gap: none of the four locates and causally tests a stage that binds harm to the requested action; none uses
two-payload selection or double-inversion interchange. Closest machinery: 2609.14759 (interchange on twins at a located
decision channel). Closest framing: 2603.18280 (routing, descriptive).
