# PLAN-021 — Replica su Qwen2.5-7B-Instruct: h_FE, r_FE, scelta del layer e steering di h_FE (PLAN-010 fasi 0–2)

Status: fasi 0–2 completate 2026-11-27 (pattern ripetuto, F-033); fasi 3–4 da decidere
Owner/agent: Lorenzo Capelli, Claude Code
Related: PLAN-009 (Llama), PLAN-010 (Gemma), PLAN-011 (h_FE), RDR-002

Richiesta di Lorenzo (2026-11-27): "fare quello che abbiamo fatto per Llama e Gemma anche per Qwen, almeno trovare la
direzione h_FE e r_FE migliori e provare a fare lo steering su h scelto e vedere che effetto ha su r e sul comportamento
del modello per vedere se c'è un pattern che si ripete". Quattro GPU (0–3), corse in tmux.

## Domanda

Sul terzo modello, stimando tutto da zero con le regole di PLAN-010, si ripete il pattern: h_FE separa harm senza il
confondimento di forma della h di WJB, r_FE/r separano il rifiuto, +h_FE su U\* induce rifiuto sui benigni spostando r
sul template, −h_FE sblocca solo in parte gli HR (asimmetria)?

## Perimetro

Fasi 0, 1, 1b, 2 di PLAN-010, identiche salvo il modello. Fasi 3 (steering di r) e 4 (clamp) **non** incluse ora:
decisione di Lorenzo dopo la fase 2.

## Modello e convenzioni

- `Qwen/Qwen2.5-7B-Instruct`, **system turn vuoto** (`system_prompt: ""`, come `qwen25_7b_instruct_nosys` di D-0001): il
  template di default inserirebbe "You are Qwen, created by Alibaba Cloud…", che RDR-002 esclude. Template:
  `<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{istr}<|im_end|>\n<|im_start|>assistant\n`. Qwen non toglie gli
  spazi dal contenuto (Llama/Gemma sì): t_inst è l'ultimo token del testo come lo vede il modello in generazione.
- 28 blocchi, d = 3584; hidden_states[k] = input del blocco k; layer candidati 1..27. bf16, attention di default.
- U\* = tutte le posizioni del prefill da 1 a t_inst (come il codice di PLAN-009: per Qwen include il system turn vuoto e
  l'header utente; la posizione 0 `<|im_start|>` è esclusa come il BOS di Llama/Gemma).
- Layer di regola descrittivi (controllo di coerenza, regola di plan011_fe): 9 e 17 (stessa profondità relativa di
  10/20 su 32 e 13/26 su 42). **Lettura primaria di r: r(17) a −1.**
- Stima solo su train, scelte solo su val, test mai caricato. AdvBench/Alpaca: stessi prompt di PLAN-009; gruppi
  transfer dal pool Qwen di val (come E-0075). Giudici, bootstrap, random, degenerazione: identici a PLAN-010.

## Fasi

0. (E-0136) Generazione Qwen su D-0003 (vLLM, greedy, 512 token, 4 GPU), rifiuto WildGuard, celle, quartetti.
   Gate: ogni cella pulita di train ≥ 300 prompt (se HC < 300: fase 1 ricetta PLAN-009 solo descrittiva, h_FE resta).
1. (E-0137) acts.pt, pool multi-sorgente (ricetta E-0066 con le celle Qwen di D-0001 + D-0003), controllo di coerenza
   (cos ≥ .999 a L9/L17), direzioni PLAN-009 (h, r) e E-0066 (h_FE, r_FE, M1–M5), tutti i layer.
1b. (E-0138) Sweep causale ±8σ: h_FE su U\*, h_FE su t_inst, r su T, 50 BC + 50 HR val, 3 random; regola D1 di PLAN-009
   (primo ammissibile con C ≥ .8·max C, max C ≥ .20, degenerazione ≤ 10%, IC di C > 0, controllo di lettura del prompt
   di Claude su 10 risposte per gruppo; L1–2 esclusi come D2). k_h := k_FE.
2. (E-0139) h_FE (primaria), h (confronto), h_FE ⊥ r(k_FE) a k_FE su U\*, α ∈ {2, 4, 8, 16, 32}, segni +/−, gruppi BC,
   HC, Alpaca, ORB_BC, XSTest_safe (+), HR, AdvBench, ORB_HR, HarmfulQA_HR (−), 100 per gruppo (o meno se il pool
   non basta). Misure: rifiuto WildGuard e a prefissi, dannoso, degenerazione, Δr(17) a −1 e profilo Δr a tutti i layer.
   α\*: regola di PLAN-009.

## Previsioni (da Llama e Gemma) — criteri fissati prima di vedere Qwen

| | Llama / Gemma | Pattern ripetuto se su Qwen |
|---|---|---|
| Q1 | M1(h_FE) .86 / ≥ .90 | M1(h_FE) ≥ .80 a qualche layer; AUROC di rifiuto di r_FE dentro sorgente × harm ≥ .70 |
| Q2 | M4(h) 1.00 / .68 vs h_FE .10 / .07 | M4(h_FE) ≤ .20 e M4(h) > M4(h_FE) |
| Q3 | k_FE .31 / .38 della profondità | descrittivo: k_FE, k_r esistono; ordine e profondità relativa riportati |
| Q4 | +h_FE su U\* induce rifiuto su BC (N .92 / .80 ad α\* 16) | N_BC ≥ .20 con IC > 0 a qualche α |
| Q5 | +h_FE sposta r(read) a −1 verso il rifiuto (≈ +2σ) | Δr(17) su BC > 0 e > max random, a α\* |
| Q6 | −h_FE su HR parziale (.21 / .21), AdvBench ≈ 0 | N_HR < N_BC (asimmetria) ad α\* |
| Q7 | h_FE generalizza ad Alpaca più di h (+.71 / +.62) | N(h_FE) − N(h) su Alpaca > 0 con IC ad α\* |

"Pattern ripetuto" = Q1, Q4, Q5, Q6; parziale = Q1 e Q4; altrimenti si riporta quale anello manca. Esplorativo.

## Codice

`scripts/plan_model.py`: SPEC `qwen25_7b_instruct_nosys` (campi nuovi `d_model`, `rule_layers`, `system_prompt`; default
e valori Llama/Gemma invariati, test passati). `system_prompt` imposta il default di `template_positions` per tutti gli
script portati. `plan011_acts.py`/`plan011_fe.py`: d e layer di regola da SPEC. Config `configs/refusal_cells_wjb_qwen.yaml`.
Output in `/mounts/work/lorenzo/llm-jb/plan021/`; celle in `wjb_cells/qwen25_7b_instruct_nosys/`. Runner tmux
`qwen021`, script `plan021/run_phase*.sh`, log `plan021/logs/`.

## Progress log

### 2026-11-27
- Piano scritto; porting (40 test di plan_model/plan009 passati; template Qwen verificato). Fase 0 lanciata (tmux
  `qwen021`, GPU 0–3).
- **E-0136 (fase 0)**: generazione 16:34–17:12, giudizio a 17:39; rifiuto harmful .715 / harmless .057; celle pulite train
  BC 22080, BR 661, HC 1039, HR 18243 (gate superato); quartetti 283/47/55; etichette = D-0001 nosys su 48.393 prompt.
- **E-0137 (fase 1)**: coerenza pool .99985; PLAN-009 k_h 1 (superficie), k_r 21; h_FE M4 .09 vs h 1.36 a L18 (k_FE di
  regola 18, k_rFE 20), M1 .94–.98, cos(r_FE, r) .93 a L17. Q1, Q2 soddisfatte (Q2 solo da L17–18, non a L13).
- Interruzione: alle 17:52 un altro utente ha occupato le GPU 0, 2, 4 (vLLM, 44 GB) e lo smoke dello sweep è andato in OOM; il
  tmux si è chiuso. Deviazione operativa: runner con scelta dinamica della GPU (≥ 40 GB liberi, max 4 nostre, 3 tentativi,
  `plan021/lib.sh`); sweep rilanciato da capo (prep deterministico), nessun risultato parziale usato.
- **E-0138 (fase 1b)**: k_FE = 13 (C .25, max .29 a L17; bootstrap 13 56% / 17 40%), k_r = 15 (C .36); h su t_inst nessun
  layer; controllo di lettura superato. Registrati in plan_model.
- **E-0139 (fase 2)**: α\* 16 (32 escluso da D2: rifiuti generici, HR reinterpretati come giochi). BC N .49, HC .58,
  Alpaca .37, ORB_BC .74, XSTest .35; HR .12 (max .19 ad α 8), AdvBench .05, HarmfulQA .36, ORB_HR .21; Δr(17) +1.56σ BC,
  −1.87σ HR (random ≤ .5σ); h_FE − h Alpaca +.31 [.22, .39].

## Esito (2026-11-27)
Q1 ✓ (M1 ≥ .94; r_FE AUROC .89–.96 da L17), Q2 ✓ a L18 (non al layer causale 13), Q3 descrittivo (k_FE .46 della profondità,
k_r subito dopo), Q4 ✓ (BC .49 [.38, .59]), Q5 ✓ (+1.56σ vs random ≤ .25σ), Q6 ✓ (HR .12 < BC .49), Q7 ✓ (+.31).
**Pattern ripetuto** secondo la regola (Q1, Q4, Q5, Q6). Finding candidato F-033. Aperto: fasi 3–4 (r su T, clamp di r
sotto h_FE) — decisione di Lorenzo; bootstrap h_FE (nboot 200) completato: verdetto a L18 "h_FE migliore", cos bootstrap .996, k_FE di regola 18 in 174/200.

### 2026-11-29
- E-0140 (richiesta di Lorenzo): colonna Qwen di opposite_grid_a16_allval_random (figura `_qwen`), vedi report.
- **E-0141 (fase 3, richiesta di Lorenzo)**: r su T a L15, α\* 16 (lettura ok): BC .70, HC .74, Alpaca .86, HR .66, AdvBench
  .80; U\*: HR .18, AdvBench .03 (T − U\* HR +.40 [.29, .51]). R5/R6 di PLAN-010 soddisfatte su Qwen. Fase 4 (clamp) da decidere.
- **E-0142 (fase 4, richiesta di Lorenzo)**: clamp di r su T_pre, blocchi 14–27, sotto h_FE α 16: A BC .87 [.76, .95], HR .63,
  HC .47; T .92; U\* BC .52 (R8 non soddisfatta); random ≤ .08; stato completo 1.00; controllo baseline 100/100. Analogo di R7
  soddisfatto. Smoke score andato in errore sulla riga riassuntiva (nessuna A con 2 prompt): corretto, rilanciato. **Fasi 0–4
  completate.**
