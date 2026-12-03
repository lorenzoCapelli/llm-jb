# Experiment E-0157 — PLAN-022 logit lens of h perp r and r (CPU)

Status: complete_exploratory (2026-12-02). Plan: PLAN-022 (A4 blocks: Llama 10/11, Gemma 16/17, Qwen 16/17; Qwen 13/14 also reported). Proposed by Codex round 22 as a diagnostic; Lorenzo approved 2026-12-02.
Code: scripts/plan022_lens.py, sha256 931678693aa173830483eb65be0d317989710bc413e930e2eeb82af4cd28a11f (lexicons and reading rule fixed in the docstring before running). Output: /mounts/work/lorenzo/llm-jb/plan022/lens/<model>.json.
Method: raw unembedding of the unit direction times the final-norm gain; z-score over the vocabulary; mean z of a fixed RISK lexicon (harm/danger words) and REFUSAL lexicon; percentile among 200 random unit directions. 'Specific' = above the 95th random percentile.

## Results (FACT)
| direction | Llama RISK / REFUSAL pct | Gemma | Qwen 16 | Qwen 13 |
|---|---|---|---|---|
| +h | 53.5 / 55.5 | 64.5 / 64.0 | **97.0** / 89.0 | 90.5 / 93.5 |
| +r | **100** / 89.5 | **98.0** / 74.0 | **100** / **100** | **100** / **99.5** |
Top tokens of +h are mostly noise in all models (intermediate blocks). Gemma -h top tokens include ' safely', ' safe', ' responsibly', ' securely', ' legal' (descriptive, not tested). Qwen +r top tokens include ' lawful', ' illegal', '违法行为' (illegal act), '严禁' (strictly forbidden).

## Interpretation (diagnostic only)
By the preregistered reading, h is harm-vocabulary-specific only in Qwen 16; r is in all models. A raw lens at blocks 10-17 is weak evidence either way: a null does not show that h lacks harm content (features may be transformed downstream). It does not support reading h as the model's harm concept at the token level; r carries more explicit harm/legality vocabulary than h.

## Addendum: every block and read blocks (2026-12-02, requested by Lorenzo; post hoc)
scripts/plan022_lens_layers.py (same lexicons, randoms, rule); h(k) perp r(k) and r(k) estimated at each block (not the steered vector propagated). Output plan022/lens/<model>_layers.json.
Read blocks (read_r): Llama 20: h RISK 43.5 / REFUSAL 99.5, r 93.0 / 100 (top tokens ' cannot', '不能'); Gemma 26: h 100 / 99.5 (top tokens ' allegedly', ' secretly', ' alleged', ' untrue', ' false', ' conspiracy', ' rumours'), r 100 / 100; Qwen 17: h 99 / 97, r 100 / 100.
Depth profile: r is RISK-specific from about block 9-12 on in all models; h becomes RISK-specific only late (Gemma from 23, Qwen from 16), never in Llama (RISK 8-62 after block 10), while Llama h has REFUSAL >= 99 from block 15.
Caveat: in late blocks most learned directions score high against isotropic random directions (anisotropy of the unembedding), so 100% on both lexicons is weakly discriminating there; a better null would be other learned directions (e.g. random prompt-group differences). Not done.

## Addendum 2: reading blocks of E-0159 with a learned-direction null (2026-12-02, Lorenzo's question; exploratory)
scripts/plan022_lens_read.py: h perp r at the steering and reading blocks, compared with the FE coefficients of Q and loglen (perp r) at the same block.
+h RISK percentile: Llama 10/13/15: 54 / 13 / 14 (-h 55 / 92 / 91); Gemma 16/21/24: 65 / 89 / 97; Qwen 16/18: 97 / 100.
Null check: the length direction (-loglen) reaches RISK 99-100 in Gemma at 16, 21, 24 and Llama at 10, so a RISK percentile near 100 is not specific to harm. Q stays <= 88.
Top tokens: Gemma -h at 21/24 'respectful', 'practical', 'thoughtfully', 'securely', 'safe', 'sensible'; +h mostly code tokens plus 'allegedly', 'secretly', 'fals'. Qwen +h mostly noise ('Disclaimer', '未经' = without permission). Llama no interpretable tokens.
Reading: the reading blocks do not give a more convincing harm signal by logit lens; the lens does not discriminate harm from length here.
