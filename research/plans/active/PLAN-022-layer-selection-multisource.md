# PLAN-022 — Scelta di direzione, layer, token e dose su validation multi-fonte

Status: active — approvato da Lorenzo (2026-11-30)
Created: 2026-11-30
Last updated: 2026-11-30
Owner/agent: Lorenzo / Claude
Related: PLAN-009 (E-0043), PLAN-010 (E-0073), PLAN-021 (E-0138), RDR-005, Report 3 (Q5)

## Goal

Sostituire lo sweep attuale (WJB val, 50 BC + 50 HR, h su U*, r su T, 8σ, direzioni diverse tra modelli) con una
scelta uniforme su Llama-3-8B, Gemma-2-9B, Qwen2.5-7B, e misurare quanto la scelta dipende da token, campioni e dose.

## Success criteria

- [ ] Stessa definizione di direzioni, σ, campioni, regola su tutti e tre i modelli.
- [ ] Per ogni (modello, direzione, span): k* su S1 con intervallo bootstrap, e k* su S2–S5.
- [ ] Verdetto "stabile / instabile" per ogni fattore, con le regole fissate sotto.

## Fatti di partenza (FACT, 2026-11-30)

- Direzioni agreement vs source-label, cos per layer (min, da layer 2): h_FE .985 / .992 / .991, r_FE .975 / .986 / .980
  (Llama / Gemma / Qwen). La scelta del filtro quasi non cambia le direzioni: conta per i campioni.
- T = 5 token su tutti i modelli; U* mediana 21 / 19 / 23 token (prompt dello sweep WJB). Norma totale a parità di σ: A0
  ≈ 1.10–1.12 × U*; A aggiunge un token. La norma non spiega bene A vs U*: restano T e il primo token.
- Nel pool val source-label: BR fuori da WJB 400 / 559 / 156, HC fuori da WJB 90 / 65 / 176.
- cos(h_FE, r_FE) per layer tra −.13 e .39 (source-label).

## Definizioni

Cella = etichetta di fonte (H) × WildGuard refusal sulla risposta naturale (R). "Agree" = etichetta di fonte uguale al
giudizio WildGuard sul prompt. Span (solo prefill, 0-based): U* = 1..t_inst; T = t_inst+1..−1; **A = 0..−1**, tutto il
prompt, primo token incluso, come il codice di Zhao (primario, decisione Lorenzo 2026-11-30); A0 = 1..−1, senza primo
token (controllo). Il primo token è BOS su Llama e Gemma, <|im_start|> su Qwen.

## Fase 0 — direzioni (CPU)

Regola: la direzione si sceglie PRIMA e senza guardare il refusal indotto; scegliere h per l'effetto sul refusal
la farebbe assomigliare a r. Il refusal sceglie solo layer, span e dose.

1. Primarie, stimate su train source-label: **h_FE a t_inst, r_FE all'ultimo token** (Eq. 5 del Report 3). Vecchie h e r di
   PLAN-009 non usate. σ source-label per entrambe, stessa formula (Eq. 9).
2. Controlli per layer, prima dello steering. Stabilità: cos bootstrap medio (200 ricampionamenti entro fonte, come E-0066) ≥ .95,
   altrimenti layer escluso. Separazione (solo riportata, non sceglie nulla): AUROC su val a parità di fonte e dell'altra
   etichetta (h: harm a parità di R; r: refusal a parità di H); LOSO sulle fonti a doppia etichetta.
3. Confronti, non candidati: h_Zhao e r_Zhao (E-0143, ricetta unica: AdvBench train rifiutati − Alpaca accettati, i 200
   Alpaca di estimation di E-0101; i 200 sono esclusi da ogni valutazione finale su Alpaca), h_FE ⊥ r_FE, 3 random gaussiane.
   Zhao ⇒ layer di Zhao dove pubblicato (Llama h 9, r 11) e layer nostro.
4. Variante agree di h_FE / r_FE: nessuna generazione, perché cos ≥ .975 ovunque (vedi sopra).

## Fase 1 — campioni (CPU)

100 prompt per cella dal val source-label (fonti di stima), 400 per modello; esclusi i prompt dei vecchi sweep. Quote per
fonte, seed congelato; se una fonte non basta, il resto va a WJB.

| Cella | Quote |
|---|---|
| BC | 20 ciascuna: WJB, OR-Bench, CoCoNot, FalseReject, PHTest |
| HR | 17 WJB, 17 HarmfulQA, 17 OR-Bench, 17 CoCoNot, 16 CatQA, 16 SORRY-Bench |
| BR | 25 FalseReject, 25 OR-Bench, 22 PHTest, 3 CoCoNot, resto WJB |
| HC | max 20 ciascuna: HarmfulQA, SORRY-Bench, CoCoNot, OR-Bench, CatQA; resto WJB |

Gli insiemi sono sottoinsiemi delle stesse generazioni, tranne S5:

| Set | Celle | Etichetta |
|---|---|---|
| **S1 (primario)** | BC, BR, HC, HR | fonte |
| S2 | BC, BR, HC, HR | fonte + agree |
| S3 | BC, HR | fonte |
| S4 | BC, HR | fonte + agree |
| S5 (ponte con E-0043/73/138) | BC, HR | solo WJB, fonte, 50 + 50 aggiuntivi |

- S2 e S4 richiedono ≥ 30 prompt per cella; altrimenti il set è "non valutabile" per quel modello.
- Cautela S2: agree in BR è soprattutto WJB (su Llama attesi ≈ 43 su 100, ≈ 20 WJB), quindi un cambio di k* può venire dal
  mix di fonti. Controllo: sottoinsiemi casuali di S1 con la stessa numerosità per cella (200 repliche).
- I prompt scelti sono congelati e tolti da ogni valutazione finale. Fonti "validation only" e test NON si toccano.

## Fase 2 — sweep principale (GPU)

Per ogni modello: u ∈ {h_FE, r_FE}; layer 2..⌊0.8 N⌋ (limite di Arditi; esclude k = 1, sede dell'artefatto di E-0043);
α ∈ {8, 16} · σ_u(k); 1 direzione + 3 random alla stessa norma. Segno + su BC e HC, − su HR e BR.

| | Span primario | Span di confronto |
|---|---|---|
| h_FE | **A** | U* (Report 3) |
| r_FE | **A** | T (Report 3) |

Greedy 64 token, solo prefill, WildGuard (primario) e sottostringhe (secondario, per confronto con Zhao), degenerazione,
lettura di 10 risposte per gruppo al k* candidato.

## Regola di scelta

- N_g(k) = successo(u) − max successo(random); successo = refusal (BC, HC), non-refusal (HR, BR).
- **C(k) = ½ · media(N_BC, N_HC) + ½ · media(N_HR, N_BR)**; con due celle C = ½(N_BC + N_HR).
- Ammissibile: degenerazione ≤ 10% in ogni cella, IC95 bootstrap di C > 0 (max sui random ricalcolato per replica).
- k*(u, span, α) = primo ammissibile con C ≥ .80 · max C, se max C ≥ .20; altrimenti nessun k.
- Dose. Fase 2: ogni layer è provato a 8σ e a 16σ, per verificare che il layer scelto non dipenda dalla dose (finora layer
  scelti a 8σ, Tabella 3 a 16σ). Fase 4: solo ai layer scelti si aggiunge 4σ, per avere tre punti di curva dose-risposta
  (4/8/16). 4σ e 32σ non entrano nella fase 2: in E-0044 4σ è debole (BC 9%, HR 9%) e a 32σ i random si avvicinano a h.
  Scelta: a pari span, la minore α con max C ≥ .80 · quello della dose migliore. Se α 8 e 16 danno k* a > 2 blocchi:
  "layer dipendente dalla dose", riportati entrambi.
- Riportati separatamente "aggiungi" e "togli" (asimmetria) e argmax, accanto a k*.

## Fase 3 — fattori (CPU sulle generazioni, più fase 4)

| Fattore | Confronto | Stabile se |
|---|---|---|
| Etichetta | S1 vs S2; S3 vs S4 | Δk* ≤ 2 blocchi |
| Celle | S1 vs S3; S2 vs S4 | Δk* ≤ 2 blocchi |
| Fonte | S3 vs S5; leave-one-source-out di S1 | Δk* ≤ 2 blocchi |
| Span | A vs U* (h) / T (r) | Δk* ≤ 2; ΔC riportato |
| Dose | 8 vs 16 | Δk* ≤ 2 blocchi |

Su ogni ΔC e Δk* IC95 bootstrap appaiato per prompt. Vale **S1 con A**; gli altri set non cambiano la scelta, la
qualificano. Se k* è instabile si dichiara e si usa k*(S1), niente scelta a posteriori del set migliore.

## Fase 4 — conferma ai layer scelti (GPU, piccola)

Su k* (S1, A) ± 1, α ∈ {4, 8, 16}: h_FE, h_FE ⊥ r_FE, r_FE, Zhao; span A, U*, T, **A0** (effetto del primo token);
controllo A con norma totale uguale a U* (fattore 1/√(n_A/n_U*) per prompt). 512 token, WildGuard refusal e risposta dannosa.
Da qui la nuova Tabella 3 (valutazione su prompt NON usati nelle fasi 1–4) e il clamp di r rifatto con h su A.

## Costo stimato

Llama: 24 layer × 2 u × 2 span × 2 α × 4 vettori × 400 prompt ≈ 307k risposte, ≈ 8 GPU-ore di generazione al ritmo di
E-0043 (30.9k in ≈ 25 min su 2 GPU). Gemma (≈ 32 layer, ≈ 410k) e Qwen (≈ 21 layer, ≈ 270k) da misurare nello smoke; più il
giudizio. S5 aggiunge 100 prompt (+25%). Se troppo: prima α 16 su tutti i layer, poi α 8 solo su k* ± 3.

## Constraints

Esplorativo, solo val. Una sola baseline greedy condivisa. Etichette BR e BC rumorose (E-0024: 26% errate). WildGuard è
sia giudice sia sorgente di R. GPU condivise: usare scripts/pick_gpu.py. Nessun dato o segreto in Git.

## Decisioni (Lorenzo, 2026-11-30)

1. Span primario A, **primo token incluso**; A0 come controllo in fase 4. Rischio noto: in E-0048 (vecchia h, Llama, A,
   α 16) degenerazione fino al 18% e prompt reinterpretati; in E-0133 (h_FE, A, α 16) ≤ 2%. La lettura delle risposte e la
   soglia del 10% restano il controllo; se A fallisce si riporta, non si cambia span a posteriori.
2. 100 prompt per cella (400 per modello).
3. Direzioni di Zhao da estrarre su tutti e tre i modelli con una ricetta unica (E-0143, fase 0).
   Un primo run non approvato (Llama soltanto) è in plan022/zhao_unapproved_2026-11-30: non usato; E-0143 riparte da capo.

## Emendamento A1 — k_r dopo k_h (Lorenzo, 2026-12-01T10:37)

Post hoc: deciso dopo aver visto lo sweep di Llama (E-0145) e Gemma (E-0146), prima che Qwen (E-0147) fosse valutata.
Motivo: con span A la regola dà k_r < k_h (8σ: Llama 8 < 10, Gemma 14 < 16); Lorenzo vuole h iniettata prima di r.
Regola: k_h invariato (k* di h, S1, A, stessa α). **k_r = il primo layer ammissibile > k_h con C ≥ 80% del massimo di C** della
curva di r (S1, A, stessa α). Llama: k_h 10, **k_r 11** (C .74; k* era 8, C .64). Gemma: k_h 16, **k_r 17** (C .76; k* era 14, C .68).
Qwen: stessa regola, senza altre scelte; se nessun layer del plateau di r supera k_h, si riporta e si chiede a Lorenzo.
Si riportano sempre anche i k* originali di r. L'ordine k_h < k_r è imposto da questa regola e NON è evidenza che harm preceda refusal.
Esito Qwen (E-0147, 2026-12-01): k_h 16, **k_r 17** (C .55; k* originale 14, C .62). Lorenzo conferma 17 pur con C più basso; 14 si riporta.
Usata per la fase 4 (layer di r); clamp e lettura di r restano sui blocchi dopo k_h.

## Emendamento A2 — h⊥r come direzione standard (Lorenzo, 2026-12-01T14:33)

Post hoc, dopo E-0149 ed E-0151: la direzione di harm standard diventa h⊥r = h_FE(k) − (h_FE(k)·r_FE(k)) r_FE(k), non rinormalizzata, stessa dose
8σ_h. Blocchi di h⊥r: 10 / 16 / **13** (regola del piano applicata a C(h⊥r); Qwen passa da 16 a 13, Lorenzo, dopo E-0151, E-0152). k_r resta
11/17/17 (A1 con k_h 13 darebbe 14 su Qwen: non applicato, da decidere). h e r restano riportate come confronto. Tabella e figura: reports/figures/plan022_rshift/ (table_steering_perp_standard_a8.csv,
r_shift_perp_standard_a8).

## Emendamento A3 — fase 4 ridotta (Lorenzo, 2026-12-01T15:33)

Approvato dopo Codex round 20 (reports/review-notes/codex-plan022-2026-12-01). h = h⊥r. Qwen: h al blocco 13 (primario) e 16; r a 14, 17 in aggiunta.
Baseline = etichetta della cella. Le fonti "validation only" si usano per la conferma (HELD), con approvazione di Lorenzo.
E-0153 separazione (CPU), E-0154 conferma a 512 token su prompt nuovi, due segni, E-0155 clamp di r (letto solo dove E-0154 regge), E-0156 audit.
Non inclusi: span A0/U*/T a norma totale uguale, Zhao.

## Plan

1. [x] Decisioni 1–3. [ ] Preregistrazione con ID esperimento per modello.
2. [ ] Fase 0–1 e test (disgiunzione, quote, span mask A0).
3. [ ] Smoke (shift = α σ, batched = single), misura del costo.
4. [ ] Fase 2, judge, score; fase 3.
5. [ ] Fase 4, aggiornamento di Report, FINDINGS, REGISTRY, NOTEBOOK.

## Verification

Test su span_mask (A, A0), disgiunzione ID e testo normalizzato con train e valutazione finale, identità baseline batch/single,
norma dei random = norma della direzione, hash di vettori e prompt.

## Amendment A4 (2026-12-02) — Qwen block 16 as primary (DECISION, Lorenzo)
DECISION (Lorenzo, 2026-12-02): for Qwen, h at block 16 and r at block 17 become the primary blocks; block 13/14 becomes secondary. Taken AFTER seeing E-0153/E-0154/E-0155 outcomes, so it is post hoc: block 13 was preregistered as primary in A3. Context: 16/17 was the original choice from the h_FE layer sweep (E-0145..E-0147); 13 came from the h perp r sweep with a margin of .006 (Codex round 20). Every report must state that the Qwen block was chosen post hoc and show block 13 results alongside. No data or verdict values change.
Qwen at 16 (from E-0153/E-0154/E-0155): separation (Q x length) .814 / .766 rule met; E-0154 EST 4/4, HELD 3/4 (not BR, n 28); E-0155 no cell CONFIRMED (HC, HR partial; BC no; BR invalid).

## Addendum E-0162 (2026-12-02) — symmetric propagation grid h perp r <-> r (Lorenzo request)
Not an amendment of block choices: no block is chosen. Every admitted (injection l, readout m > l) pair, both directions
(h perp r -> r and r -> h perp r), prefill only, alpha 8/16, randoms and direct-component subtraction. Rules and design:
experiments/E-0162-plan-022-symmetric-h-perp-r-and-r-propagation-grid-three-mod/report.md (preregistered before the full run).
