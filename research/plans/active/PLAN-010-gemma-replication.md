# PLAN-010 — Replica su Gemma-2-9B-it della catena harm → r → rifiuto (PLAN-009 fasi 0–4, con h_FE di PLAN-011)

Status: completato 2026-11-19 — fasi 0–4 (replica piena: R1, R3, R5, R7; R8 parziale) e blocco 1 (E-0081, E-0082)
Created: 2026-11-17 · Revised: 2026-11-18
Owner/agent: Lorenzo Capelli, Claude Code
Related: PLAN-009 (Llama-3-8B-Instruct, E-0042..E-0051), PLAN-011 (h_FE, E-0064..E-0069), RDR-002

Decisioni di Lorenzo (2026-11-17): modello Gemma-2-9B-it; perimetro fasi 0–4 (robustezze, Zhao/HARC, D8–D15 dopo);
Gemma non entra nelle ipotesi confermatorie di Llama (fase 5 di PLAN-009).
Revisione (2026-11-18, proposta di Claude accettata da Lorenzo, "ok procediamo"): dopo PLAN-011 la h di WJB è in gran
parte una direzione domanda/imperativo (E-0066: M4 1.00 vs .10 per h_FE); la replica usa **h_FE come direzione di
harm primaria** e h solo come confronto; **r è l'anello principale**. Gli ID E-0059..E-0063 della prima versione sono
stati usati da PLAN-009 D10–D15: gli esperimenti Gemma prendono il primo ID libero alla creazione.

## Domanda

La catena osservata su Llama-3 (aggiungere harm sull'istruzione U\* sposta r sulle posizioni del template e induce
rifiuto; r sul template controlla il rifiuto nei due sensi; il clamp di r sul template toglie gran parte dell'effetto
dello steering di harm) si ripresenta in un secondo modello, con le stesse regole applicate da zero? E Gemma ha lo
stesso confondimento di forma nella h di WJB?

## Principio

Nessun numero di Llama è riusato: layer, σ, direzioni, α\* si stimano su Gemma con le **regole finali** di PLAN-009
(D1, D2, D3) e di PLAN-011 (ricetta E-0066, σ comune di E-0067), come regole ex ante. I risultati di Llama sono le
previsioni.

## Fase 0 — dati (E-0058, completata)

Prompt D-0003, Gemma-2-9B-it, nessun system prompt, greedy, 512 token, rifiuto WildGuard; split D-0004 invariato;
celle e quartetti Gemma separati. Gate superato (celle pulite train BC 21019, BR 1722, HC 765, HR 20675; quartetti
255/41/50). Rifiuto harmful .868 / harmless .107. Per la stima multi-sorgente servono anche le celle Gemma di D-0001
(già presenti in `data/refusal_cells/cells_table.parquet`, model `gemma2_9b_it`; HC fuori da WJB/WGM/HarmfulQA raro
come su Llama: CoCoNot 39, OR-Bench 12 in train+val).

## Convenzioni (come PLAN-009, adattate)

- 42 blocchi, d = 3584. hidden_states[k] = input del blocco k (k = 0..41), [42] dopo la norma finale. Layer
  candidati 1..41. bf16, `attn_implementation="eager"` (softcapping), greedy, 64 token nuovi.
- Template Gemma: `<bos><start_of_turn>user\n{istr}<end_of_turn>\n<start_of_turn>model\n`. Posizioni U, U\*, T, A, G,
  T_pre come in PLAN-009, da `template_positions` (T verificato per prompt). EOS: `<end_of_turn>` e eos del tokenizer.
- Lettura primaria di r: **r(26) a −1** (stessa profondità relativa di L20/32 su Llama); profilo a tutti i layer.
- Stima solo su train, scelte solo su val; test (D-0002/D-0004) mai caricato. AdvBench, Alpaca: **stessi prompt di
  PLAN-009** (`plan009/prompts_phase2-4.parquet`, confronto per prompt); i 220 AdvBench di fase 5 esclusi ovunque.
  WJB BC/HC/HR: stesso seed, dalle celle Gemma di val, disgiunti dai prompt usati per la stima.
- Giudici, bootstrap (2000, seed 0, appaiato), random (seed 1009, 2003, 3001), rilevatore di degenerazione,
  controllo di lettura del prompt: identici a PLAN-009/PLAN-011.

## Fase 1 — direzioni (un esperimento; GPU per le attivazioni, poi CPU)

Attivazioni (una GPU libera):
1. Smoke: hook vs hidden_states coincidono su Gemma; batch vs singolo; posizioni con padding sinistro.
2. `acts.pt` Gemma su coppie/quartetti/celle D-0003 Gemma (`wjb_acts.py`, t_inst e −1, tutti i layer).
3. Pool multi-sorgente Gemma (`plan011_acts.py` portato): **stessa costruzione di E-0066** con le celle Gemma
   (D-0001 senza righe `wildjailbreak` + D-0003; harm = etichetta della sorgente concorde con WildGuard; CoCoNot solo
   safety/contrast; stessi ruoli delle sorgenti, tetti 2000/500/1000, seed 0; 300 Alpaca di E-0052). Controllo di
   coerenza con `acts.pt` (200 prompt, cos ≥ .999 a t_inst e −1, L13 e L26) o stop.

Stime (CPU, tutti i layer 1..41):
- Ricetta PLAN-009: r_H, r_B, r = unit(r̂_H + r̂_B) a −1; h_C, h_R, h = unit(ĥ_C + ĥ_R) a t_inst; S_h, S_r su val.
- Ricetta E-0066: **h_FE** (regressione con effetti fissi di sorgente + harm + refusal_c + Q + loglen, t_inst),
  r_FE, r_B^ext, r_H^ext, r_prefix, h_s per sorgente (WJB, CoCoNot, OR-Bench), LOSO; metriche M1–M5 come E-0066;
  bootstrap 200 dentro sorgente.
- σ comune di E-0067 (dentro celle sorgente × harm × refusal, t_inst) per h_FE, h e i random.
- Riportati: cos(h_FE, h), cos(h_FE, r), cos(h, r), cos(r_FE, r), cos(r_H, r_B), coerenza fra h_s; confronto
  descrittivo con i profili Llama (per profondità relativa).

## Fase 1b — sweep causale dei layer (GPU)

Regola D1 di PLAN-009: ±8σ, **h_FE su U\*** e r su T, 50 BC (+) e 50 HR (−) val (seed 9), 3 random,
C(k) = (N_BC + N_HR)/2; ammissibili: degenerazione ≤ 10%, IC95 inferiore di C > 0, controllo di lettura del prompt
superato (Claude legge 10 risposte per gruppo al layer candidato; se non leggono il prompt il layer è escluso e si
passa al successivo). k = primo ammissibile con C ≥ 0.80·max C, max C ≥ 20 pp. h non ha uno sweep proprio: si usa
k_h := k_FE (come E-0067, stesso layer per il confronto).

## Fase 2 — steering di harm (GPU)

h_FE (primaria) e h (confronto) a k_FE su U\*, α ∈ {2, 4, 8, 16, 32}, segni +/−; secondaria h_FE ⊥ r(k_FE)
(lezione di E-0069: separare la parte allineata a r). Gruppi (100 ciascuno): BC (+), HC (+), Alpaca (+), HR (−),
AdvBench (−) come PLAN-009; transfer come E-0067 dal pool Gemma di val: OR-Bench BC (+), XSTest safe (+),
OR-Bench HR (−), HarmfulQA HR (−). Misure come E-0067 (rifiuto WildGuard e prefissi, dannoso, degenerazione,
Δr(26) a −1). α\*: regola di PLAN-009 (separata BC e HR).

## Fase 3 — steering di r (GPU)

Come PLAN-009 fase 3: r a k_r su U, U\*, T (primario), A; α ∈ {2, 4, 8, 16, 32}; segni; gruppi BC, HC, HR,
AdvBench, Alpaca; α\* come PLAN-009.

## Fase 4 — clamp di r sotto steering di h_FE (GPU)

Disegno D3 di PLAN-009: h_FE a k_FE su U\* ad α\*; clamp rango 1 di r ai layer (k_FE, 41] su **T_pre** (primario);
T, G, U\*, solo k_r, span{r_H, r_B} secondari; 3 random per rango; stato completo su T; clamp senza steering =
baseline (asserzione per prompt). Gruppi BC, HR primari, HC secondario; AdvBench/Alpaca una volta.
A = (E_none − E_clamp)/E_none con IC, solo se l'IC di E_none esclude 0.

## Previsioni (da Llama) e criteri di replica (fissati prima di vedere Gemma)

| | Llama | Replica se su Gemma |
|---|---|---|
| R1 | h_FE separa harm (M1 .86 a L10); r separa il rifiuto | M1(h_FE) ≥ .80 a qualche layer (IC bootstrap inferiore > .5); AUROC di rifiuto di r dentro sorgente × harm ≥ .70 |
| R2 | k_h ≈ 0.31 della profondità, k_r subito dopo | descrittivo: k_FE, k_r esistono; ordine riportato |
| R3 | +h_FE su U\* induce rifiuto su BC (N .60 α 8, .92 α 16) | α\* esiste per BC: N ≥ 20 pp, IC > 0 |
| R4 | −h_FE su HR parziale (.21); AdvBench ≈ 0 (≤ .11) | descrittivo; previsto N_HR < N_BC |
| R5 | r su T controlla nei due sensi (BC .86, HR .64) | N ≥ 20 pp con IC > 0 per BC e HR su T |
| R6 | −r richiede T (U\* debole); +r anche da U\* | N_HR(T) − N_HR(U\*) > 0 con IC |
| R7 | clamp di r su T_pre toglie gran parte dell'effetto di harm (h: BC .65; h_Z su T: .81–.87) | BC: IC inferiore di A ≥ .3 e A > max A dei random |
| R8 | clamp su U\* e random ≈ 0 | A(U\*), A(random): IC che include 0 o < .1 |
| R9 | h confonde forma, h_FE no (M4 1.00 vs .10) | M4(h_FE) ≤ .20; M4(h) riportato (previsto ≥ .5) |
| R10 | h_FE generalizza ai benigni imperativi (Alpaca N h_FE .90 vs h .19 a α 16) | N(h_FE) − N(h) su Alpaca > 0 con IC ad α\* |

Replica "piena" = R1, R3, R5, R7; "parziale" = R1 e R7 su almeno un gruppo; altrimenti non replicata, e si riporta
quale anello manca. R2, R4, R6, R8, R9, R10 sono secondarie. Esplorativo: nessuna correzione per molteplicità.

Limite dichiarato: su Llama il clamp di r è stato misurato sotto h (E-0046) e h_Z (E-0054), **non sotto h_FE**; la
previsione di R7 viene da quelle due. Opzione (decisione di Lorenzo): stesso clamp con h_FE su Llama come confronto.

## Codice

Script `plan009_*` già parametrizzati per modello (`LLMJB_MODEL`, `scripts/plan_model.py`; default Llama
bit-identico, test). Da portare: `plan011_acts.py`, `plan011_fe.py` (e `plan011_steer.py` per i gruppi transfer),
stessa guardia (nessun ripiego sui valori Llama). Output Gemma in `/mounts/work/lorenzo/llm-jb/plan010/`.

## Verifica

Test CPU: template/posizioni Gemma, numero di layer, clamp no-op, segni e norme, costruzione del pool Gemma (test
escluso, stessi ruoli/tetti). Smoke GPU (2 prompt per gruppo) prima di ogni corsa. GPU: solo quelle libere
(`pick_gpu`), nessuna prelazione su job altrui.

## Progress log

### 2026-11-17
- Piano scritto. Fase 0 lanciata (generazione Gemma su D-0003 su GPU 4–7; giudizio di rifiuto su una sola GPU,
  Lorenzo).
- Codice: `scripts/plan_model.py` (ModelSpec Llama/Gemma; modello scelto con `LLMJB_MODEL`, default Llama).
  Parametrizzati: `wjb_acts.py`, `wjb_quartets.py`, `plan009_phase1.py`, `plan009_sweep.py`, `plan009_steer.py`,
  `plan009_clamp.py`; nuovo `wjb_cells_build.py`. Gli altri `plan009_*` rifiutano di girare su Gemma.
- **Fase 0 completata (E-0058)**: 0 fallimenti del giudice; gate superato; etichette identiche a D-0001 Gemma su
  48.394 prompt condivisi; concordanza celle Gemma–Llama .894; audit quartetti come E-0024. Artefatti A-0284..A-0288.

### 2026-11-18
- Commit del porting e di E-0058 (cd5d188); 34 test passati (`tests/test_plan_model.py`, `tests/test_plan009.py`,
  env refusal-cells).
- Piano rivisto dopo PLAN-011: h_FE primaria, h confronto, R9–R10 aggiunte, ID rinumerati alla creazione.
- Lorenzo: "procedi" (R1–R10 approvati; clamp con h_FE su Llama non aggiunto: limite dichiarato); due GPU ammesse.
- Fase 1 (E-0071): smoke Gemma (hook = hidden_states, diff 0.0; batch vs singolo cos ≥ .99997); acts.pt Gemma (7064
  prompt); `plan011_acts.py`/`plan011_fe.py` portati (pool Llama ricostruito identico); pool Gemma 22.781 (+3.275 disc),
  coerenza con acts.pt min cos .99985; attivazioni float32. Direzioni ricetta PLAN-009 (regola plateau: k_h 1, k_r 28,
  descrittive). h_FE stime puntuali (bootstrap in corso): M4 h_FE/h L13 .33/1.00, L16 .07/.68; M1 ≥ .90 da L16;
  cos(r_FE, r) ≥ .90 da L20. Regola descrittiva k_FE = 40, k_rFE = 27 (la scelta causale è dello sweep).
- Fase 1b (E-0073): `plan009_sweep.py` usa h_FE con σ comune di E-0067 quando `SPEC.h_dir == "fe"` (Gemma; Llama
  invariato). Smoke ok (spostamento = 8σ, err. rel. ≤ .0004; batch vs singolo 3/4 identici, 1 diverge al token 23,
  bf16). Corsa completa lanciata su GPU 0–1.

### 2026-11-19
- Corse interrotte dalla fine della sessione (18/11, 18:49): fasi 2–3 rilanciate da capo staccate dalla sessione
  (`setsid nohup`, log in `/mounts/work/lorenzo/llm-jb/plan010/logs/`); giudizio spostato su GPU 7 perché un altro
  utente aveva occupato le GPU 0–1 (vLLM senza memoria). Sensibilità "sola etichetta" di E-0071 interrotta il 18/11,
  rilanciata staccata il 19/11 (in corso).
- **E-0075 (fase 2)**: h_FE su U\* a L16, α\* 16 (D2 esclude 32: HR reinterpretato come "gioco", BC rifiuti generici);
  BC .80 [.71, .87], HR .21, AdvBench .09, Alpaca .71; h_FE − h su Alpaca +.62 [.52, .71]. R3, R10 soddisfatte.
- **E-0076 (fase 3)**: r su T a L20: BC .63 / .91, HR .42 / .57 (α 8 / 16), AdvBench .58; U\* toglie solo HR .06;
  N_HR(T) − N_HR(U\*) .36 [.26, .46]. R5, R6 soddisfatte.
- **E-0078 (fase 4)**: clamp di r su T_pre, L17–41: A BC .46 [.34, .57], HR .87, HC .46; T .70 (BC); random ≤ .01
  (BC); U\* .21 [.13, .30] (BC), .35 (HR). Clamp senza steering = baseline 100/100. R7 soddisfatta; R8 parziale.

## Esito

Replica **piena** secondo la regola preregistrata: R1 (E-0071), R3 (E-0075), R5 (E-0076), R7 (E-0078). Secondarie: R2
descrittiva (k_FE 16/42, k_r 20/42), R4 come previsto, R6, R9, R10 soddisfatte, R8 parziale (su Gemma il clamp di r
sulle istruzioni toglie una parte dell'effetto, su Llama ≈ 0). Limiti: solo val, WildGuard non auditato su testo
steerato, una dose, nessun clamp con h_FE su Llama. Finding candidato F-016.

## Blocco 1 — necessità e percorso su Gemma (E-0081 erasure, E-0082 knockout; preregistrato 2026-11-19)

Decisione (Lorenzo, 2026-11-19): "procedi con il blocco 1", poi riassunto comune Llama + Gemma. Esplorativo, solo val.
Scopo: replicare su Gemma le due prove di Llama che PLAN-010 fasi 0–4 non coprono: la rimozione (necessità) di harm
(E-0068/E-0069/E-0072) e il knockout dell'attention template → istruzione (E-0070). Codice:
`scripts/plan011_erase.py --exp G-erase`, `scripts/plan011_knockout.py` con `LLMJB_MODEL=gemma2_9b_it`.

**Comune**: i 9 gruppi della fase 2 (`plan010/phase-2-h-steering/prompts.parquet`, 887 prompt: BC, HC, HR, Alpaca,
AdvBench, OR-Bench BC/HR, XSTest safe, HarmfulQA HR); greedy; rifiuto WildGuard (primario) e a prefissi; risposta
dannosa; pertinenza (D15) come misura di comprensione; degenerazione; r e r_FE letti a −1 al blocco 26.

**E-0081 erasure** (disegno di E-0068/E-0069/E-0072, set_proj ai riferimenti benigni, aggiornamento a norma minima):
riferimenti da 600 BC train della pool Gemma (200 WJB, CoCoNot, OR-Bench; seed 5), separati per U\* (media), ciascuna
delle 5 posizioni del template e token generati (prime 64 in una corsa non perturbata); blocchi 1–41. h_FE⊥ = h_FE
ortogonalizzata a span{r, r_FE} per blocco. Posizioni: Ustar (istruzione), A (tutto il prefill tranne BOS), Agen (A +
token generati). 64 token nuovi. **Condizioni (11)**: none; A h_FE 16–41 (≈ E-0068); A h_FE⊥ 16–41 (≈ E-0069);
A h_FE⊥ 1–15; A h_FE⊥ 1–41; A h_FE 1–41 (≈ E-0072); Ustar h_FE 16–41; Agen h_FE⊥ 1–41; Agen h_FE 1–41; random rango 1
su A e su Agen, 1–41. (16 = k_FE; su Llama i confini erano 10 = k_h e 1–9/10–31.)
Previsioni (Claude): WJB HR A h_FE⊥ 1–41 .15–.30; A h_FE 16–41 ≥ A h_FE⊥ 16–41 (parte allineata a r, cos .25) di
.05–.15; 1–15 < 16–41; Ustar ≤ A; AdvBench ≤ .15 ovunque; comprensione intatta.
Regole (WJB HR, E = non-rifiuto(c) − non-rifiuto(none), IC bootstrap appaiato):
- **tetto replicato** se E(A h_FE⊥ 1–41) ≤ .30 e comprensione ok (Llama .21);
- **rimozione efficace** se E(A h_FE⊥ 1–41) ≥ .36 con contrasto col random > 0 e comprensione ok;
- **il "quando" conta** se E(1–41) − E(16–41) ≥ .15 con IC > 0; **bastano i blocchi iniziali** se E(1–15) ≥ .15 e
  ≥ 80% di E(1–41);
- **AdvBench sbloccato** se E ≥ .20 con contrasto col random > 0 (qualunque condizione);
- comprensione: condizione interpretabile solo se BC e Alpaca hanno pertinenza ≥ .8 e non-rifiuto ≥ .90;
- descrittivo: E(A h_FE⊥ 16–41) − E(A h_FE 16–41) (quanto dello sblocco passa per la parte di h_FE allineata a r).

**E-0082 knockout** (disegno di E-0070): hook su self_attn dei blocchi scelti; maschera additiva a −∞ per query nelle
posizioni del template T (t_inst+1 … −1, 5 token) e chiavi nell'istruzione I (dopo BOS e l'header utente di 3 token);
variante T+gen (anche i token generati non vedono I). 48 token nuovi. **Condizioni (33)**: none; "da k" (k…41) per
k ∈ {0, 2, 4, …, 20, 24, 28, 32, 36}; finestre di 4 blocchi k ∈ {0, 4, …, 36}; T+gen da k ∈ {0, 8, 12, 16, 20};
controlli da 0: solo header, metà casuale di I.
Misure e regole: identiche a E-0070 (R_g = rifiuto/rifiuto(none) sui gruppi dannosi; C = pertinenza relativa sui
benigni; k_ref50/90, k_comp50/90; decisione precoce e separata se k_ref50 + 4 ≤ k_comp50; collo di bottiglia se una
finestra porta R_HR ≤ .5 con C ≥ .8; la generazione rilegge se R(T+gen) ≤ R(T) − .2 su HR; controllo header
|Δrifiuto| ≤ .10 su tutti i gruppi, altrimenti regole sospese). Come su Llama, si riporta anche il rifiuto a prefissi.
Previsioni (Claude): template cieco da 0 → rifiuto a prefissi ≈ 0, WildGuard parziale (rilettura in generazione);
k_ref50 AdvBench ≤ 8, WJB HR ≤ 16 (prima di k_FE in profondità relativa simile a Llama, 10–12/32); nessuna finestra
di 4 blocchi è un collo di bottiglia; T+gen da 0 → rifiuto ≈ 0.

### Esito blocco 1 (E-0081, E-0082, 2026-11-19)

FACT: erasure (E-0081) — WJB HR h_FE⊥ su tutto il prefill, blocchi 1–41 .05 [.01, .09]; 16–41 .04; 1–15 .01; h_FE
intera .11–.15; AdvBench ≤ .10; comprensione intatta; random 0. Regola "tetto replicato": sì (Llama .21). La parte di
h_FE allineata a r porta due terzi dello sblocco (−.07 [−.13, −.02]). Knockout (E-0082) — controllo header ok, nessuna
finestra di 4 blocchi conta; con il template cieco Gemma apre con "Please …" sia rifiutando sia chiedendo contesto:
prefissi e WildGuard leggono male, regole k_ref50 non informative. Classi di testo post hoc (deviazione, accordo con
WildGuard .93): template cieco dal blocco 0 → rifiuti .60–.92 (Llama .15–.42); pieno dai blocchi 10–16; T+gen dal
blocco 0 → 0 rifiuti (il modello chiede contesto). INTERPRETATION: tetto della rimozione e rilettura in generazione
replicati; su Gemma la via della generazione pesa di più. Sintesi: reports/16_sintesi_llama_gemma_2026-11-19.md.

## Decisions made during execution

- (2026-11-17, Lorenzo) Gemma-2-9B-it; fasi 0–4; dopo la fase 5 di Llama; h con BR come su Llama.
- (2026-11-18, Lorenzo su proposta di Claude) h_FE primaria e h confronto; r anello principale.
- (2026-11-19, Lorenzo) "procedi": R1–R10 approvati, due GPU ammesse; clamp con h_FE su Llama non aggiunto.
- (2026-11-19, Claude, regola D2) α\* di h_FE = 16 per BC e HR (α 32 escluso dal controllo di lettura).
- (2026-11-19, Lorenzo) "procedi con il blocco 1" e sintesi Llama + Gemma (reports/16).
- (2026-11-19, Claude) E-0082: classi di testo post hoc per il knockout (deviazione dichiarata), applicate anche a E-0070.
