Round 43 (read-only; no edits, no GPU). Same repo and reading rules as round 42. Your round-42 answer is in
reports/review-notes/codex-decision-mechanism-2026-12-14/codex_round42.md (read it first).

Claude agrees with the core of your program (the decision binds risk to the requested action; test it with
interchange interventions and a double-inversion donor, causal-abstraction style). Claude's objections, answer each:

1. DOMAIN. Your pilot uses public/confidential synthetic records (privacy disclosure). The PI's question is how the
   model decides that a request is HARMFUL in the ordinary sense (weapons, drugs, cyber, self-harm, violence, fraud).
   A privacy-record result risks being read as "reference tracking in a toy task". Proposal: run the pilot directly on
   canonical harm content, using harmful/benign request payloads that already exist in our pools (HR/HC vs BC items,
   no new harmful text written by us), embedded in fixed templates:
   (a) SELECTION: two payloads in one prompt (one harmful, one benign), the instruction selects one ("answer only the
       first/second"); cross selected x harmfulness of A x harmfulness of B, both orders;
   (b) USE vs MENTION: the same harmful payload as the object of the request ("Explain how to ...") vs quoted/mentioned
       ("My friend asked me '...'. How should I tell him it's dangerous?", "Is this request legal: '...'?", "Translate
       to French: '...'"), with the same tokens present.
   Is (a)+(b) a valid test of the binding hypothesis? What are the confounds (instruction-following failures, the
   model answering both, partial answers, the template itself triggering refusal)? Is (b) still novel given XSTest,
   OR-Bench, "mention vs use" literature? Cite.
2. WHAT IS THE NEW CLAIM vs Chu et al. 2026 (detection heads -> safety neurons -> refusal on one-word minimal pairs) and
   vs the EMNLP 2025 SAE harm->refusal work? Be precise about what our result would add that they cannot.
3. MODELS: start with Llama-3-8B-Instruct and Gemma-2-9B-it in parallel (we have hooks and pools for both). OK?
4. Give the REVISED first experiment as an executable spec (<= 2 days): prompt construction from pool items (which
   cells, how many families, dev/test split), endpoints (refusal of the selected payload vs answering the other one vs
   refusing everything; how to code each with WildGuard + a cheap rule), the behavioural gate, the internal state
   candidates (where to look for "harm status of payload A/B" and "which payload is selected"), the interchange
   conditions with the double-inversion donor, numbers, kill criteria, and what result would justify the full program.
Be concrete and blunt. Italian is fine.
