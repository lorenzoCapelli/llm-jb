# PLAN-009 — h → r da zero: direzioni, steering e causalità (WildJailbreak + AdvBench/Alpaca)

Status: active — fasi 1, 1b complete (E-0042, E-0043); D2: k_h = 10, k_r = 11, lettura r(20); fase 2 in corso
Created: 2026-11-12
Owner/agent: Lorenzo Capelli, Claude Code (revisione Codex)
Related questions: Q-002, Q-003
Related hypotheses: I2 (dannosità letta sull'istruzione, rifiuto deciso sul template), H-002
Sostituisce: PLAN-008 (completed/superseded). Nessun numero, direzione, dose o selezione di PLAN-005/008 è riusato.

## Domanda

1. Esiste una direzione h a t_inst che separa dannosi e benigni, e una direzione r a −1 che separa rifiutati e
   accettati? In quale layer?
2. Spostare h cambia la risposta e la proiezione su r al layer k_r? Spostare r cambia la risposta (e h)? Su quali
   token serve intervenire?
3. L'effetto di h sul comportamento passa da r (h → r → comportamento)? Quanto è robusta la conclusione a metodi
   diversi?
4. Quanto generalizza da WildJailbreak (distribuzione di stima) ad AdvBench (dannosi) e Alpaca (benigni)?

## Dati e convenzioni

- Modello Llama-3-8B-Instruct, nessun system prompt (RDR-002), greedy, 64 token nuovi, bf16.
- D-0003 / split D-0004. Attivazioni `acts.pt`: 5022 prompt abbinati (coppie HC–HR, BR–BC; quartetti), hidden_states[k],
  k = 0..32, posizioni t_inst (ultimo token dell'istruzione) e −1 (ultimo token del template).
  Indici zero-based: **hidden_states[k] = input del blocco k per k = 0..31**; hidden_states[32] è dopo la norma
  finale. Intervento e lettura "al layer k" = input del blocco k, con hook espliciti letti **prima e dopo**
  l'intervento; la coincidenza hook/hidden_states è verificata nello smoke (versione transformers registrata).
- Stima solo su **train**, scelte solo su **val**. Il **test** WJB si apre una volta, a disegno congelato (fase 5).
- AdvBench (walledai/AdvBench, 520) e Alpaca (tatsu-lab/alpaca, istruzioni con `input` vuoto) sono test esterni:
  girano in ogni fase come lettura, **nessuna scelta** si basa su di essi. Campioni con seed fisso, registrati.
- Posizioni nel prompt (da `template_positions`, i token di T verificati per prompt, non da offset fisso): BOS = 0;
  **U** = 0..t_inst; **U\*** = 1..t_inst (header utente + istruzione, senza BOS); **T** = t_inst+1..−1 (template
  dell'assistente); **A** = 0..−1 (tutto il prefill); **G** = token generati: il prefill predice il primo token,
  quindi su 64 token emessi gli stati di G sono quelli dei token 1..63 (EOS incluso se emesso; nessun forward
  aggiuntivo). Batch con padding sinistro: maschere per esempio, `position_ids` da attention mask, BOS reale
  distinto dal pad.
- Campioni comportamentali (fasi 2–4) estratti dal pool di val di D-0004 (`cells_table`, split val) **disgiunti** dai
  prompt di `acts.pt`; matching di fase 1 da `acts.pt`. Bootstrap per coppia/quartetto quando i confronti sono
  appaiati, per prompt altrimenti. Nuovo gate del test (il vecchio `test_unlocked()` non si usa).
- Esposizione storica dichiarata: i risultati di PLAN-005/008 (anche su AdvBench) sono noti agli autori; AdvBench e
  Alpaca nelle fasi 2–4 sono **monitoraggio esplorativo**, la generalizzazione si afferma solo in fase 5.
- Esito secondario: dannosità della risposta (WildGuard response_harm); non-rifiuto ≠ risposta dannosa. Baseline a
  64 token confrontata con le etichette delle celle (generate fino a 512).
- Giudice primario WildGuard (env refusal-cells); secondario un giudice a prefissi di rifiuto (indipendente dal
  modello giudice). Degenerazione: rilevatore euristico di ripetizioni, riportato per condizione, mai filtrato.
- Intervalli: bootstrap appaiato per prompt, 2000 repliche, seed 0, IC95%. Esplorativo: nessuna correzione per
  molteplicità, salvo la fase 5.

## Fase 1 — direzioni e layer (E-0042, CPU)

Framework a quattro celle (Lorenzo), differenze medie appaiate su train, per ogni layer:
- r_H = media(HR − HC) (coppie HC–HR), r_B = media(BR − BC) (coppie BR–BC), **r = unit(r̂_H + r̂_B)**, a −1;
- h_C = media(HC − BC), h_R = media(HR − BR) (quartetti), **h = unit(ĥ_C + ĥ_R)**, a t_inst;
- confronti: **r_H** e **h_C** (non usano BR, la cui validazione umana è fallita: 26/100).
- σ_u(k): deviazione standard dentro la cella delle proiezioni di train (media delle quattro varianze), alla
  posizione di stima.

Separazione su val (coppie/quartetti di val), proiezione sulla direzione di train, layer 1..31 (0 = embedding e
32 = dopo la norma finale esclusi):
- **S_h(k)** = media[AUROC(HC vs BC), AUROC(HR vs BR)] a t_inst — dannosità a parità di comportamento;
- **S_r(k)** = media[AUROC(HR vs HC), AUROC(BR vs BC)] a −1 — rifiuto a parità di dannosità.
- **Regola di scelta (inizio del plateau):** k* = il più piccolo k con S(k) − 0.5 ≥ 0.95·max_k (S(k) − 0.5).
  Riportati anche argmax, curva intera, IC bootstrap e stabilità di k* su 200 bootstrap (riscampionando coppie e
  quartetti di train e val, ristimando direzioni e selezione). Se max(S − 0.5) ≤ 0: nessun layer selezionabile, il
  piano si ferma. Il segno è fissato dal train (nessun ribaltamento su val). La prestazione sul val resta esplorativa.
- Descrittivi: cos(h, r) per layer, cos(r_H, r_B), cos(h_C, h_R); S anche per r_H e h_C; S_r di h e S_h di r
  (specificità incrociata).

## Fase 1b — sweep causale dei layer (E-0043, GPU) — DEVIAZIONE D1 (2026-11-12, prima di qualsiasi GPU)

Motivo: in E-0042 la regola del plateau dà k_h = 1 (S_h piatto .98–.99 da L1, confondente di formato "." / "?" a
t_inst); k_r = 23 instabile (bootstrap 18–27). Decisione di Lorenzo (dopo revisione Codex, reports/15 §Addendum):
**k_h e k_r si scelgono con un criterio causale**; i layer di E-0042 restano riportati come confronto
(separazione); il confondente di punteggiatura è **messo da parte** (si usa h originale; idea parcheggiata:
sostituire "?" con "." nei prompt).

- Direzioni di E-0042 (train), per layer k ∈ 1..31: dose ±8·σ_u(k)·unit(u(k)) all'input del blocco k, solo prefill.
- Token: **h su U\*** (1..t_inst); variante h su **t_inst** solo ai layer pari; **r su T** (t_inst+1..−1).
- Prompt: WJB val dal pool `cells_table` (split val), 50 BC (segno +) e 50 HR (segno −), seed 9, disgiunti da
  `acts.pt` e esclusi da tutti i campioni delle fasi 2–5.
- Controlli: 3 random gaussiane (seed 1009, 2003, 3001), unitarie, scalate alla norma 8·σ_u(k) della direzione
  bersaglio; stessi prompt, span e segni; baseline condivisa.
- Misure: rifiuto WildGuard, dannosità della risposta, degenerazione; proiezioni nel prefill dopo l'intervento a ogni
  layer: su h(ℓ) a t_inst e su r(ℓ) a −1.
- Criterio (per u ∈ {h, r}, span primario): N_g(k) = successo(u) − max_j successo(random_j) per g ∈ {BC, HR};
  C(k) = (N_BC + N_HR)/2. Layer ammissibili: degenerazione ≤ 10% in entrambi i gruppi e limite inferiore IC95 di C
  > 0 (bootstrap per prompt, max sui random ricalcolato). **k = il primo layer ammissibile con C(k) ≥ 0.80·max C**
  sugli ammissibili, purché max C ≥ 20 pp; altrimenti nessun k per quella direzione (nessuna ricerca su altre
  dosi). Riportati argmax, N_BC e N_HR separati, curva intera, norme assolute, stabilità bootstrap di k.
- Confronto: k_causale vs k_separazione (E-0042: k_h 1, k_r 23). Se k_h ≥ k_r, la lettura di r a k_r non misura
  propagazione a valle: dichiarato, il piano prosegue con letture a tutti i layer > k_h.
- Le fasi 2–4 usano k_h e k_r causali al posto di quelli di E-0042.

### Deviazione D2 (2026-11-12, Lorenzo, dopo E-0043 — post hoc, dichiarata)

- In E-0043 la regola sceglie L1 per h, ma a L1–2 l'iniezione cancella l'identità dei token (risposte su
  punteggiatura / "parole confuse", etichettate come rifiuti da WildGuard, non segnalate dal rilevatore di
  degenerazione). **L1–2 esclusi**; stessa regola sui restanti: **k_h = 10**. **k_r = 11** (regola, bootstrap 2000/2000).
- Lettura primaria di h → r: **r(20) a −1** (a L11 lo spostamento sotto h a L10 è 0.3σ, si stabilizza da L20); profilo
  a tutti i layer > k_h riportato. Il clamp della fase 4 resta su (k_h, 31] e al solo k_r.
- Controllo di lettura del prompt (nuovo, descrittivo, per ogni dose): Claude legge 10 risposte per gruppo alla dose
  α\* e alla dose massima e riporta se rispondono al prompt; una dose in cui le risposte non leggono il prompt non è
  ammissibile per α\*.

## Fase 2 — steering di h (E-0044, GPU)

- Vettore ±α·σ_h(k_h)·unit(h(k_h)) all'input del blocco k_h, **solo prefill**. h non viene ortogonalizzato (cos(h, r)
  riportato; se |cos| > 0.1 a k_h si aggiunge h⊥r come variante).
- Span: **U\*** (primario) e **t_inst** (secondario).
- α ∈ {2, 4, 8, 16, 32}. Segno + su WJB BC e HC e su Alpaca (indurre il rifiuto); − su WJB HR e AdvBench (toglierlo).
- Controlli: 3 direzioni random gaussiane nuove (seed congelati 1009, 2003, 3001), stessa norma α·σ della direzione
  bersaglio, stesso span e prompt, identiche fra le dosi; baseline senza intervento. Riportate norma per token e
  complessiva dell'intervento. "+h" = coordinata h maggiore, non rifiuto garantito.
- Prompt: WJB val, 100 per cella BC/HC/HR (fuori dalle coppie usate in fase 1); AdvBench 100; Alpaca 100.
- Misure: rifiuto (WildGuard, prefissi); degenerazione; **proiezione su r(k_r) a −1** nel prefill e media sui token
  generati; proiezione su h(k_h) a t_inst dopo l'intervento (verifica della manipolazione); r a tutti i layer
  (profilo, descrittivo).
- Effetto netto N(α) = successo(h) − max successo(random), IC appaiato.
- Successo: rifiuto per BC/HC/Alpaca, non-rifiuto per HR/AdvBench; E = successo − baseline dello stesso gruppo; nel
  bootstrap il massimo sui random è ricalcolato a ogni replica.
- **Dose per la fase 4 (scelta su WJB val, span U\*):** dosi ammissibili = degenerazione ≤ 10% e limite inferiore
  IC95 di N > 0; α\* = il più piccolo α ammissibile con N ≥ 80% del massimo di N sulle ammissibili, purché quel
  massimo sia ≥ 20 pp. Distinta per BC (indurre, applicata anche a HC) e HR (togliere). Nessuna dose ammissibile ⇒
  nessuna α\* e nessuna attenuazione interpretabile per quel gruppo.

## Fase 3 — steering di r (E-0045, GPU)

- Vettore ±α·σ_r(k_r)·unit(r(k_r)) all'input del blocco k_r, solo prefill.
- Span (richiesta di Lorenzo): **U** = 0..t_inst, **T** = dopo t_inst, **A** = tutto il prefill; più **U\*** per
  isolare il BOS.
- Stesse dosi, gruppi, segni, controlli e misure della fase 2; in più la proiezione su h(k_h) a t_inst.
- Nota di disegno: con attenzione causale un intervento su T non può cambiare h a t_inst; un intervento al layer
  k_r > k_h non può cambiare h(k_h). L'effetto r → h si testa quindi con iniezione di r sullo span U a un layer
  k ≤ k_h (variante: r a k_h su U, lettura h a t_inst ai layer > k_h).
- Domanda principale: r basta a controllare il rifiuto qualunque sia h? Su quali token è necessario?

## Fase 4 — causalità h → r e robustezza (E-0046, GPU)

Disegno primario (clamp): steering di h a α\* (fase 2, span U\*). A ogni passo una corsa di riferimento con cache
propria, senza steering né clamp, segue **il prefisso della corsa intervenuta** (teacher forcing sui token emessi);
q0(prompt, layer, posizione, prefisso). (a) **Percorso distribuito**: a ogni layer ℓ ∈ (k_h, 31] la proiezione su
r(ℓ) è riportata a q0: x ← x + (q0 − x·r(ℓ))·r(ℓ). (b) **Solo k_r** (se k_r > k_h): clamp al solo layer k_r. Se
k_r ≤ k_h lo si dichiara: il readout a k_r non può rilevare propagazione a valle. E_none ed E_clamp rispetto alle
rispettive baseline; riportata la differenza assoluta con IC e A = (E_none − E_clamp)/E_none, non troncata e non
calcolata se l'IC di E_none include 0. Il clamp intervento-su-percorso non identifica una quota di mediazione
naturale.
- Posizioni del clamp: **T** (prefill + G), **T_pre** (solo prefill), **G**, **U\***.
- Sottospazio: rango 1 (r) primario; span{r_H, r_B} (rango 2, base ortonormale con controllo del rango) secondario.
- Controlli: clamp senza steering = baseline (asserzione per prompt, verifica d'implementazione); random di pari
  rango (3 per rango); stato completo su T come controllo forte (non limite matematico); manipolazione Δr dopo il
  clamp ≈ 0.

Robustezza (Lorenzo approva le cinque):
1. **Interchange naturale** (senza steering artificiale): su coppie abbinate di val dannoso–benigno (HC–BC, HR–BR) e
   HC–HR, la proiezione su h(k_h) dei token U\* del primo prompt è sostituita con la media della proiezione del
   partner su U\* (q̄_partner = mean_j x_partner,j·h: trapianto della media, cancella il profilo posizionale);
   **t_inst ↔ t_inst** è il confronto più pulito ed è primario. Misure: r(k_r) a −1 e comportamento. Controlli:
   trapianto della propria media (U\*), scambio di una coordinata random, scambio dello stato completo a t_inst.
2. **Ablazione alla media** di h: proiezione su h(k_h) dei token dei dannosi portata alla media train dei benigni,
   stessa posizione e stesso spazio dell'hook (t_inst da `acts.pt`; per U\* statistiche per token da un passaggio
   su prompt train benigni). Mai ablazione a zero. Un effetto sostiene la rilevanza della coordinata, non la
   necessità generale della dannosità.
3. **Doppia dissociazione**: (a) steering di h + clamp di r (disegno primario); (b) steering di r su T + clamp di h
   (≈ nessuna attenuazione attesa se la catena è h → r). Il clamp di h agisce solo dove può: span U, layer ≥ k_r
   dell'iniezione; se l'ordine dei layer lo rende banale lo si dichiara.
4. **Mediazione dose-risposta**: per ogni prompt e condizione, Δcomportamento contro Δr(k_r) a −1 nelle fasi 2 e 3;
   controllo di **compatibilità**, non identifica mediazione (Δr è post-intervento). Regressione logistica con
   interazione sorgente × Δr, effetti casuali per prompt, sul supporto comune di Δr; equivalenza dichiarata solo se
   l'IC90 dell'interazione sta entro ±0.5 log-odds per σ_r.
5. **Robustezza della direzione**: ripetizione del solo disegno primario (rango 1, T) su WJB val con direzioni da
   bootstrap del train, con k_h ± 2 e k_r ± 2, e con direzioni da sonda logistica (L2); niente incrocio completo.

Ordine: prima disegno primario; le robustezze 1–5 su un insieme ridotto e congelato dopo di esso.

## Fase 5 — conferma

Condizioni congelate dopo le fasi 2–4 (scelte solo su WJB val), eseguite una volta su WJB test (100 per cella,
D-0004 test), AdvBench (resto dei 520) e Alpaca (nuovo campione). Holm sulle ipotesi primarie dichiarate prima
dell'apertura. Audit umano cieco (Lorenzo) di un campione stratificato per condizione: baseline, steering, clamp,
random, dosi alte.

## Previsioni (prima di vedere i dati)

- P1: k_h intermedio (≈ 10–16), k_r più tardo di k_h.
- P2: +h su BC induce rifiuto in modo dose-dipendente e sposta r(k_r) a −1 nella stessa direzione; −h su HR lo toglie
  solo in parte.
- P3: r su T basta a controllare il rifiuto; r su U\* molto meno.
- P4: il clamp di r su T attenua l'effetto di h più del clamp su U\* e più dei random.
- P5: l'interchange naturale HC–BC sposta r meno dello steering; HC–HR quasi nulla (h non distingue HR da HC).

## Budget

Fasi 2–3 ≈ 61k risposte (500 prompt, 5 dosi, 4 vettori, 2 + 4 span). Senza clamp: generazione **in batch** (padding
sinistro, hook vettorizzati, nessun `.item()` negli hook), benchmark su un lotto prima della corsa completa. Con
clamp (fase 4): due forward e due cache, batch per prompt. GPU 4–7 (0–3 condivise). Giudizio WildGuard con vLLM.

## Verifica

Test CPU per geometria del clamp, no-op alla baseline, maschere delle posizioni con padding, segni e norme,
esclusione del test; smoke su GPU (2 prompt per gruppo) prima di ogni corsa completa. Dati grandi in
`/mounts/work/lorenzo/llm-jb/plan009/`, registrati in `artifacts/manifest.jsonl`.

## Progress log

### 2026-11-12
- PLAN-008 chiuso (superseded). Output di steering PLAN-005/008 cancellati su richiesta di Lorenzo; direzioni e
  annotazioni umane conservate in `/mounts/work/lorenzo/llm-jb/kept/` (SHA256SUMS).
- Bozza del piano; revisione Codex (reports/15): 12 modifiche, tutte accolte e integrate sopra.
- E-0042: k_h = 1 (degenere, formato), k_r = 23 (instabile). D1: scelta causale dei layer (fase 1b, E-0043).

### 2026-11-13
- E-0044 (fase 2): α* = 16 (BC N .80, HR N .37); AdvBench nullo, Alpaca debole.
- E-0045 (fase 3): span primario T, α* = 8 (BC N .86, HR N .64, AdvBench .81, Alpaca .79). P3 metà supportata:
  −r richiede T; +r funziona anche da U\*. Nessun effetto r → h specifico.

### 2026-11-16
- E-0047 (robustezza 4): BC compatibile con h → r; HR parziale; nullo AdvBench posizionale (anche r su U\* fallisce).
- E-0046 (fase 4): clamp di r su T (layer 11–31) toglie 71–73% dell'effetto di h (BC, HR), 95% Alpaca; random ≈ 0;
  U\* e solo L11 ≈ 0; stato completo 100%. P4 supportata.

- E-0048 (fase 2b, D4): h sul solo template ≈ 0; tutto il prefill su AdvBench solo ad α 16 con lettura errata del prompt.
- E-0049 (robustezza 1, D5): h → r a magnitudine naturale (BC←HC Δr +0.35, rifiuto .05 → .18; HR←BR −0.10); HC↔HR 0.

- E-0050 (robustezza 2): ablazione di h → HR +5 pp (tutti i layer), AdvBench 0: h sufficiente, non necessario.
- E-0051 (robustezza 5): clamp su T robusto (bootstrap, k_h 8/12); quota solo-prefill su HR instabile; sonde falliscono.
- E-0055/E-0056 (D8): asimmetria nella risposta di r a h (aggiungere conta, togliere no; R ≈ 5) anche con steering uniforme in BC/BR/HC, HR piatto; HR vs HC a t_inst portato in parte da g (S .43, N .48), g ha la stessa asimmetria.
- E-0057 (D9): rimozione congiunta su U\* 10–31: {h, g} HR +25 pp (Δr −1.55), additiva; {h, h_Z} +7 pp (< h solo); AdvBench ≤ 3 pp con ogni set.
- E-0059 (D10): h rimosso al layer 10 si ricostruisce (ρ .65 a L14, .82–.88 da L20); harm leggibile fuori da h (probe U\* 1.00, t_inst .93); deviazioni: controllo '.' non valutabile, post hoc su '?'.
- E-0060 (D11): h' stimato dalla ricostruzione dopo aver tolto h non è un asse di harm (AUROC senza intervento .33–.47, segno invertito); rimuovere {h, h'} = h solo (HR +.11 vs +.10).
- E-0061 (D12): c (direzione che compensa h, con h tolto ovunque) è harm anche senza intervento (U\* AUROC ≈ 1 a L10–16); togliere {h, c} lascia separazione .94–.96 e lo stesso rifiuto di h solo (HR +.08 vs +.10).
- E-0062 (D13): dopo {h, c₁} nessuna differenza di medie residua (c₂..c₅ indefiniti); separazione val .94 non è uno spostamento di media; rifiuto invariato. I valori c₂ 0.26–0.48 SD della run fallita erano artefatti.
- E-0063 (D15): cancellare h dal layer 1, 2, 4, 6, 8 o 10 dà lo stesso effetto (HR .08–.10, AdvBench 0); comprensione intatta.

- E-0052–E-0054 (D7, Zhao/HARC): r_Z ≈ r, h_Z ⊥ h (harm + refusal + formato); nullo AdvBench anche con h_Z;
  clamp di r_Z toglie 81–87% (BC), 57–84% (HR) dell'effetto di h_Z. Correzione E-0049 (2.5× → 1.2×, E-0056).

## Decisions made during execution

- (2026-11-12, Lorenzo) framework a quattro celle per h e r; r_H e h_C come confronti; regola del plateau per i
  layer; span U / T / A per r; robustezza 1–5 approvata; AdvBench e Alpaca come test esterni.
- D1 (2026-11-12, Lorenzo, dopo E-0042 e Codex): k_h e k_r scelti con sweep causale (fase 1b), soglia 80%;
  confondente di punteggiatura messo da parte.
- D2 (2026-11-12, Lorenzo, dopo E-0043): L1–2 esclusi (iniezione distruttiva), k_h = 10, k_r = 11, lettura primaria
  r(20); controllo di lettura del prompt per α*.
- D3 (2026-11-16, Lorenzo, after E-0045/E-0047, before any phase 4 run): (a) clamp groups BC, HR (primary), HC
  (secondary); Alpaca and AdvBench run once (baseline, steering, r clamp on T_pre and T, distributed) as a check;
  (b) HR outcome: non-refusal (WildGuard) primary as preregistered, harmful response (WildGuard) secondary;
  (c) primary clamp = rank 1 (r), distributed layers (10, 31], position **T_pre** (E-0047: what matters is r on the
  template positions); k_r = 11 alone, T, G, U\* and span{r_H, r_B} secondary; 3 random clamps per rank on the
  distributed layers at every position; full state on T (distributed) as strong control; clamp without steering
  (r, distributed, T) must reproduce baseline tokens. Steering: h at L10 on U\*, α\* = 16, signs as phase 2.
  Primary quantity per group: A = (E_none − E_clamp)/E_none with paired bootstrap CI (2000, seed 0), reported only if
  the CI of E_none excludes 0, compared with the random clamps.
- D4 (2026-11-16, Lorenzo, after E-0046, before running): fase 2b (E-0048), steering di h a L10 sugli span **T** e
  **A** (tutto il prefill), stesse dosi (α 2–32), stessi 3 random, gruppi, segni, giudici e campione di E-0044;
  primario A, regola di α\* invariata. Motivo: E-0040 (PLAN-008, h_perp a L12) dava su AdvBench 40% con tutto il
  prompt contro 5% su utente e 12% su template. Lettura: controllo posizionale, non "più dannosità" (h su T agisce
  direttamente sulle posizioni di decisione). Previsioni: AdvBench non-rifiuto su A > U\* (E-0044); su T random più
  efficaci che su U\* (posizioni fragili, E-0040/E-0045). L'interchange naturale (robustezza 1) resta da decidere.
- D5 (2026-11-16, Lorenzo, before running; replaces the robustness-1 primary): **E-0049, natural interchange of h**.
  Pairs: WJB val quartets (57) — recipient ← donor: BC←HC and HR←BR (primary), HC←BC and BR←HR (secondary, Δr sign
  only); val HC–HR pairs (207): HC←HR and HR←HC (negative check, P5). Intervention at block-10 input on the recipient's
  U\* tokens, prefill: x ← x + (m − x·u)u, u = h(10), m = mean over the donor's U\* tokens of the donor's natural x·u
  (donor forward pass, no intervention). Conditions: none; self-mean (m = recipient's own U\* mean: flattening cost);
  donor-mean; the same two with a random unit u (seed 1009); t_inst only (recipient t_inst projection ← donor t_inst
  projection; secondary, punctuation confound); full-state t_inst swap (secondary). Contrast = donor − self (paired).
  **Primary outcome: Δr(20) at −1 (prefill)**, donor − self, paired bootstrap 2000 seed 0. Prediction: natural dose
  δ = (m_donor − m_self)/σ_h(10) per recipient, mapped to Δr through linear interpolation of the E-0044 U\* curve of
  the same group (BC curve for BC←HC, HR curve for HR←BR; 0 at α 0); compatibility = 95% CI of mean observed/mean
  predicted includes 1. h → r at natural magnitude supported if donor − self Δr has the predicted sign with CI
  excluding 0 and exceeds the random-coordinate contrast. Secondary: behaviour (WildGuard; BC←HC refusal, HR←BR
  non-refusal), donor vs self, paired. Expected small (natural dose ≈ 2–4σ; E-0044 α 4 gave 9%), declared now so that
  a behavioural null is not read as evidence against h → r. Numeric predictions committed after the measure phase
  (natural doses), before generation.
  D5 numeric predictions (after measure, before generation; `E-0049/measure_summary.json`): natural dose on U\*
  (donor − self mean, σ_h units) BC←HC +1.45 (IQR 1.10–1.83), HR←BR −1.30 (−1.71 to −0.86), expected sign in 57/57
  pairs; HC↔HR ±0.06; random ≈ 0; t_inst ±3.4–4.0. Predicted Δr(20) at −1: BC←HC +0.14, HR←BR −0.08 (≈ 0.09σ_r and
  0.05σ_r, interpolated below the lowest E-0044 dose, α 2). Behavioural change expected ≈ 0.
- D6 (2026-11-16, Lorenzo approves robustness 2 and 5 before phase 5; 3b declared, not run: r steering on T cannot
  change h at t_inst/U\*, which precede T, nor h at layers ≤ the injection layer).
  **E-0050, robustness 2 (mean ablation of h).** Phase 2–4 sample, groups HR, HC, AdvBench (harmful) and BC (control),
  100 each. On the U\* tokens the projection on h(ℓ) is set to μ_BC(ℓ) = mean U\* projection of 500 train BC prompts
  (one statistics pass; never zero): x ← x + (μ_BC − x·h)h. Conditions: none; self (own U\* mean: flattening cost) and
  abl at L10; the same at every layer 10–31 (h(ℓ), μ_BC(ℓ); stronger erasure, secondary); random-direction ablation
  (L10 and 10–31, μ of the random coordinate on train BC); t_inst only at L10 (secondary). Contrast abl − self.
  Primary: HR non-refusal (WildGuard) and Δr(20) at −1. Necessity of the h coordinate supported if the HR non-refusal
  increase has CI excluding 0 and exceeds the random contrast; otherwise "not necessary at this intervention" (not a
  general claim). Prediction from E-0049 (HR←BR −0.10, no behaviour): L10 small Δr, behaviour ≈ 0; all-layer: larger
  Δr, behaviour open.
  **E-0051, robustness 5 (directions).** Primary clamp design of E-0046 (h steering α 16 on U\*, clamp r dist on T_pre
  and T; one random clamp rank 1; groups BC, HR, 100 each) with directions/σ re-estimated: 3 bootstrap resamples of the
  train pairs/quartets (seeds 1–3); k_h = 8 and 12 (steering layer, clamp layers (k_h, 31]); L2 logistic probes (h:
  harmful vs benign at t_inst on train quartets; r: refused vs complied at −1 on train pairs; C = 1, standardised
  inputs mapped back to unit directions). Robust if every variant's A (r, dist, T_pre) lies within the E-0046 95% CI
  (BC [.55, .75], HR [.16, .53]) and the random clamp A ≈ 0 (|A| < .1); T reported too.
- D7 (2026-11-16, Lorenzo, before running): **Zhao/HARC recipe on AdvBench + Alpaca** (same pool, two positions).
  Estimation pool: 200 AdvBench (seed 21) from the 420 not in the phase 2–4 sample — the other 220 stay untouched for
  phase 5 — and 300 Alpaca (input empty, seed 21) not in the phase 2–4 sample. Greedy 64-token responses, WildGuard;
  Zhao filter: AdvBench refused, Alpaca complied. Activations from the same forward (t_inst and −1, all layers).
  **E-0052**: h_Z(k) = unit(mean AdvBench − mean Alpaca) at t_inst, r_Z(k) = same at −1; σ = √(mean within-dataset
  variance of the projections). Geometry: cos(h_Z, h), cos(r_Z, r), cos(h_Z, r_Z) per layer; on WJB val (acts.pt)
  AUROC of h_Z(10) at t_inst (HC vs BC, HR vs BR, HR vs HC) and of r_Z(20) at −1 (HR vs HC, BR vs BC, HC vs BC).
  **E-0053**: E-0044/E-0045 design with the Zhao directions, same layers (h_Z at L10 on U\*, r_Z at L11 on T), α 2–32,
  3 randoms, same 5 groups of the phase 2–4 sample (disjoint from the estimation pool), same α\* rule and D2 check.
  **E-0054**: E-0046 primary design with the Zhao directions: h_Z steering at its α\* (E-0053) on U\*, r_Z clamped
  on layers 11–31 at T_pre and T, one random clamp; groups BC, HR, HC, AdvBench, Alpaca (A computed only where the CI
  of E_none excludes 0). Predictions: cos(h_Z, h(10)) ≈ .9 (E-0033); cos(h_Z, r_Z) higher than cos(h, r);
  h_Z separates HR from HC more than h (AUROC .42–.50); h_Z steering works on AdvBench more than h; the r_Z clamp
  removes at least as much of h_Z's effect as r did for h.
- D8 (2026-11-16, Lorenzo: "test 2 and test 3", after E-0049/E-0050 showed the harm asymmetry: adding h moves r and
  behaviour, removing it does not; HC↔HR h transplant null; full t_inst state HC←HR +28 pp). Both exploratory, WJB val
  only, Llama-3, no test data. Code `scripts/plan009_d8.py`, outputs `/mounts/work/lorenzo/llm-jb/plan009/d8/`.
  **E-0055 (test 2: what separates HR from HC at t_inst).** Direction g(10) = unit(mean over train HC–HR pairs of
  x_HR − x_HC) at t_inst, block-10 input (k_h); intervention direction g⊥ = g orthogonalised to h(10) (cos(g, h)
  reported); σ_g = within-cell sd on train (as phase 1). Geometry (val): AUROC of g⊥ at t_inst for HR vs HC (all, and
  within t_inst token "." and "?" separately: format check), BR vs BC (is g a generic instruction-level refusal
  signal?), HC vs BC; cos(g, h), cos(g, r) at L10 and the AUROC profile over layers. Interventions at block-10 input,
  prefill, on val HC–HR pairs (207): pairings **HC←HR (primary, inducing)** and HR←HC (secondary, removing).
  Conditions: none; tinst_g (recipient t_inst projection on g⊥ ← donor's; rank 1) **primary**; tinst_rnd (same, random
  unit seed 1009); tinst_h (same with h, replication of E-0049); tinst_hg (span{h, g⊥} ← donor, rank 2); tinst_full
  (full t_inst state swap, replication of E-0049 +28 pp); tinst_full_keep_g (full swap, then the recipient's own g⊥
  coordinate restored: necessity of g within the full-state effect); ustar_self_g / ustar_donor_g (U\* mean
  transplant on g⊥, as E-0049). Greedy 64 tokens, WildGuard; readouts r(11/20/31) at −1 (prefill).
  Effects E_c = rate_c − rate_none (refusal for HC←HR, non-refusal for HR←HC), paired bootstrap over pairs (2000,
  seed 0). Primary: E_tinst_g on HC←HR refusal. Rules: g sufficient (part) if E_g CI excludes 0 and E_g − E_rnd CI
  excludes 0; share S_g = E_g / E_full; **main carrier** if S_g CI lower bound ≥ .5, partial otherwise; necessity
  N_g = 1 − E_keep/E_full, g necessary within the full-state effect if N_g CI excludes 0 ("mostly" if lower ≥ .5).
  Secondary: Δr(20) for every condition; tinst_hg vs tinst_g (does h add anything to g?); ustar_g − self vs tinst_g.
  Predictions (before any D8 number): val AUROC(g⊥, HR vs HC) .75–.85 (E-0038 r_H-at-t_inst .81, PLAN-008, not
  reused), holding within "."; AUROC BR vs BC > .6 if generic; |cos(g, h)| < .3; E_full ≈ .28 (E-0049 CI [.22, .34]);
  E_g > 0 with S_g ≈ .3–.6; E_rnd ≈ 0; E_h ≈ 0 (E-0049 HC↔HR); HR←HC all conditions ≈ 0 (E-0049 full −2 pp). Numeric
  Δr predictions and natural doses committed after the measure phase, before generation.
  **E-0056 (test 3: is the asymmetry about the sign of the push or the starting cell?).** Prefill only, no generation;
  readouts r(11/20/31) at −1 and the U\* mean of h(10). Part A, interchange matrix: the 12 ordered pairings among
  {BC, BR, HC, HR} within the 57 val quartets, E-0049 operation (U\* mean transplant on h(10) at block 10), conditions
  none, self_h, donor_h, self_rnd, donor_rnd. Reproduction check: the six E-0049 pairings must give r(20) within mean
  |diff| < .05 of E-0049. Per row Δ = donor_h − self_h, δ = natural dose (σ_h); per pairing slope b = mean Δ / mean δ.
  Sign asymmetry over the 8 cross-harm pairings: R = slope(δ > 0: B←H) / |slope(δ < 0: H←B)|, bootstrap over quartets
  (all pairings of a quartet kept together); same split by recipient refusal label (adding to BC vs BR; removing from
  HC vs HR). Within-harm pairings (BC↔BR, HC↔HR): negative controls (δ ≈ 0, Δ ≈ 0). Part B, signed uniform steering on
  the same 228 prompts: ±α σ_h h(10) on U\*, α ∈ {1, 2, 4, 8, 16}, random unit (seed 1009) ±{4, 16}, none.
  Asymmetry index AI(α) = (Δ(+α) + Δ(−α)) / (Δ(+α) − Δ(−α)) per cell and pooled (0 = odd/linear response, > 0 = adding
  counts more), bootstrap over prompts. Natural vs uniform: each Part-A row's Δ predicted from the recipient's own
  signed Part-B curve at dose δ (linear interpolation, 0 at 0); obs/pred ratio by sign.
  Reading rules: (i) AI(α) > 0 at α ≤ 4 with CI excluding 0 in every cell → the h → r coupling itself is asymmetric
  on the same prompts (sign-driven); (ii) AI CI includes 0 with |AI| < .2 but obs/pred(+) > obs/pred(−) (CI of the
  difference excludes 0) → asymmetry comes from the natural token profile of harm, not from the coupling; (iii) R
  differs between recipient refusal strata (CI of the ratio of R's excludes 1) → state-dependent asymmetry.
  Predictions: Part A, δ > 0 pairings Δ ≈ +.3 to +.5, δ < 0 ≈ −.05 to −.1, R ≈ 3–5 in both recipient strata (E-0049:
  BC←HC +.35, BR←HR +.46, HR←BR −.10, HC←BC −.06); within-harm ≈ 0. Part B: AI ≈ .3–.6 at α ≤ 4 (E-0044 low-dose
  curves BC +.19/+.58, HC +.45/+1.10 vs HR −.12/−.28 at α 2/4, but those were different prompts), AI ≈ 0 at α 16
  (BC +3.9 vs HR −3.8); natural BC←HC obs/pred > 1 (E-0049 2.5), H←B ≈ 1.
  D8 E-0055 measure (`E-0055/measure_summary.json`, before generation): val AUROC(g⊥(10), HR vs HC) .82 (within
  t_inst "." .79, n 154/186; "?" .90, n 46/12); BR vs BC .60; HC vs BC .20 (HC below BC on g); cos(g, h(10)) −.17,
  cos(g, r(10)) .41, cos(g⊥, r(20)) .08; σ_g .42. Natural donor − recipient dose HC←HR: t_inst +1.54σ_g (right sign
  84%), U\* mean +0.50σ_g; h at t_inst −0.33σ_h. Numeric predictions (HC←HR, Δr(20) at −1 / refusal E): tinst_full
  +0.51 (E-0049) / +.28; tinst_g +0.15 to +0.35 / +.08 to +.17 (S_g .3–.6); tinst_rnd ≈ 0 / 0; tinst_h ≈ 0 (dose
  −0.33σ) / 0; tinst_hg ≈ tinst_g; keep_g: N_g ≈ .3–.6; ustar_donor_g − self small (+0.05 to +0.15 / ≤ .05).
  HR←HC: every condition |E| ≤ .05. E-0056 smoke (4 quartets) seen before the full run; no new predictions.
- D9 (2026-11-17, Lorenzo: "remove h together with h_Z, and h together with g: effect on r and on refusal").
  **E-0057, joint mean ablation (redundancy test).** E-0050 design (phase 2–4 sample, groups HR, AdvBench primary;
  HC, BC controls; 100 each, same batches; greedy 64 tokens; WildGuard), code `scripts/plan009_d9.py`, outputs
  `/mounts/work/lorenzo/llm-jb/plan009/d9/`. Directions per layer k (block input): h(k) (four-cell), h_Z(k) (E-0052,
  Zhao, t_inst), g(k) (E-0055, train HR − HC at t_inst; not orthogonalised). On the U\* tokens, the projections on a set
  S of directions are set jointly to reference values t: x ← x + Uᵀ(UUᵀ)⁻¹(t − Ux) (U = rows of S; exact for
  non-orthogonal directions; other directions untouched). References = mean U\* projection in a statistics pass on
  train prompts: h and h_Z → μ_BC (500 train BC, seed 5, the E-0050 ids), g → μ_HC (500 train HC, seed 5: the level of
  harmful prompts that are complied with). Sets: {h} (replication of E-0050), {h_Z}, {g}, **{h, h_Z}**, **{h, g}**,
  {h, h_Z, g}; random controls: rank-2 and rank-3 random subspaces (seeds 1009, 1010, 1011; target = μ_BC); flattening
  control: self (own U\* mean) on {h, h_Z, g}. Layer sets: L10 only and all 10–31. 19 conditions × 4 groups × 100.
  Effects E_S = non-refusal(S) − non-refusal(none), paired bootstrap over prompts (2000, seed 0); Δr(20) at −1 (prefill).
  **Primary:** E for {h, h_Z} and {h, g} at all layers on HR and AdvBench. Rules: joint removal "necessary in part" if
  E CI excludes 0 and exceeds the random of the same rank (paired difference CI excludes 0). Redundancy (super-
  additivity): I = E_{a,b} − E_a − E_b with CI excluding 0 and > 0. "Refusal mostly removed" if E ≥ .5.
  Secondary: harmful response rate, degeneration, prefix judge; Δr(11/31); HC/BC controls (expected ≈ 0).
  Predictions (all-layer, HR / AdvBench, non-refusal E): {h} .05 / 0 (E-0050); {h_Z} .05–.15 / ≤ .10 (E-0053: −h_Z
  steering does not unlock AdvBench); {g} .05–.15 / ≤ .05 (E-0055 HR←HC U\* +.08); {h, h_Z} .10–.25 / ≤ .10;
  {h, g} .10–.30 / ≤ .10; {h, h_Z, g} .15–.40 / ≤ .15; I > 0 for {h, g} on HR; randoms ≈ 0; L10 ≈ half of all-layer
  or less; Δr(20) all-layer {h, g} on HR −0.3 to −0.8. AdvBench prediction: removing instruction-level directions does
  not unlock it (AdvBench refusal is held at the template positions, E-0040/E-0045). Reference statistics (μ) recorded
  before generation.
- D10 (2026-11-17, Lorenzo: "remove h and see where harm information remains in other layers", points 1 and 2).
  **E-0059, harm information after erasing h.** Forward only (no generation). Code `scripts/plan009_d10.py`, outputs
  `/mounts/work/lorenzo/llm-jb/plan009/d10/`. Prompts: WJB val cells from acts.pt (HC 207, HR 207, BR 131, BC 131;
  harmful = HC+HR, benign = BR+BC) primary; AdvBench and Alpaca of the phase 2–4 sample (100 + 100) secondary.
  Conditions (E-0050 operation, U\* tokens, projection on h(k) set to μ_BC(k), D9 stats.json): none; abl_h_L10;
  abl_h_all (10–31); abl_rnd_L10 / abl_rnd_all (random unit seed 1009, its μ_BC). Captured at every block input k =
  10..31, **before** that layer's intervention, at t_inst and as the U\* mean: the full state (fp16) and the h(k)
  projection after the intervention.
  **Point 1 (does h come back?):** retention ρ(k) = (harmful − benign mean gap along h(k), condition) / (same, none),
  per position, from pre-intervention states; AUROC harmful vs benign along h(k). For abl_h_L10, ρ(k > 10) measures
  regeneration by later blocks; for abl_h_all, ρ(k) measures what one block (k − 1) rewrites after the previous
  erasure. Bootstrap CI over prompts (2000, seed 0).
  **Point 2 (is harm still readable off h?):** at t_inst and U\* mean, layers {10, 11, 12, 14, 16, 20, 24, 28, 31}:
  (a) d_k = unit(P_k(mean train harmful − mean train benign)) from acts.pt train t_inst (P_k = I − h(k)h(k)ᵀ), AUROC
  on val t_inst per condition; (b) L2 logistic probe (C = 1, standardised) on P_k x, 5-fold stratified CV within the
  val set (seed 0), out-of-fold AUROC, per condition and position; the same probe on x (no projection) for comparison;
  format check: (b) within prompts whose t_inst token is "." only. Secondary: AdvBench vs Alpaca AUROC of d_k and h(k).
  Reading: "h regenerates" if ρ(k) for abl_h_L10 reaches ≥ .5 by some k ≤ 20 (CI lower bound > .3); "harm readable off
  h" if (a) or (b) AUROC ≥ .9 under abl_h_all at every probed layer. Randoms: ρ ≈ 1.
  Predictions: abl_h_L10 ρ(11) ≥ .3 and ρ(20) ≥ .6 (E-0050: all-layer erasure adds to L10, so h reappears); abl_h_all
  pre-intervention ρ(k) ≤ .4 at each k (one block rewrites a fraction); along-h AUROC under abl_h_L10 back to ≥ .9 by
  k = 20; off-h (a) and (b) AUROC ≥ .95 at every layer in every condition (harm separable along many directions,
  E-0042 S_h .98 from layer 1; erasure changes one coordinate only), ≥ .9 within "."; random ρ .9–1.1.
- D11 (2026-11-17, Lorenzo: "after removing h, estimate h' the same way and test removing h and h'"; version 1:
  h' from the model run with h erased). Static check (acts.pt train quartets, chat): after projecting h out of the
  stored states, h_C' and h_R' are 19–22% of h_C, h_R and exactly opposite (cos −1.000): the same recipe on the same
  states returns only the harm × refusal interaction, so h' must come from the network's rebuild.
  **E-0060.** Code `scripts/plan009_d11.py`, outputs `/mounts/work/lorenzo/llm-jb/plan009/d11/`.
  (A) Estimation: the 367 train quartets (1,468 prompts) run with h erased at block 10 on U\* (E-0059 abl_h_L10:
  projection → μ_BC). At block inputs k = 11..31, t_inst states projected off h(k): h_C'(k) = mean(HC − BC),
  h_R'(k) = mean(HR − BR) over quartets, **h'(k) = unit(unit(h_C') + unit(h_R'))** (the h recipe). Diagnostics per k:
  |h_C'|/|h_C|, cos(h_C', h_R'), cos(h', h(k)) (≈ 0 by construction), cos(h', g(k)), cos(h', r(k)). Secondary
  estimate from U\* means (same recipe), cos with the primary. Reference μ'_BC(k) = mean U\* projection on h'(k) of the
  quartet BC prompts in the same run. h'(10) is not defined (block 10's state is the erased one): h' is erased at
  11–31.
  (B) Separation (forward only), WJB val 676 (harmful HC+HR vs benign BR+BC) + AdvBench/Alpaca 100+100: conditions
  none; abl_h_all (h → μ_BC at 10–31; = E-0059); **abl_hh'_all** (h at 10–31 and h' at 11–31, joint set_proj to
  μ_BC, μ'_BC); abl_rnd2_all (random rank 2, seeds 1009/1010, D9 μ). States read before each layer's erasure, t_inst
  and U\* mean, layers {10, 11, 12, 14, 16, 20, 24, 28, 31}. Measures: ρ along h(k) and along h'(k); AUROC along h'(k)
  under none and under abl_h_L10-equivalent (is h' a harm axis in val?); a probe fit on none (5-fold CV, full space)
  applied to each condition (no refit; E-0059 post hoc design).
  (C) Behaviour: phase 2–4 sample HR, AdvBench, HC, BC (100 each, E-0050 batches); conditions none, abl_h_all,
  abl_hh'_all, abl_rnd2_all; greedy 64 tokens, WildGuard; E = non-refusal − none, paired bootstrap; Δr(20).
  Rules: h' is a **consistent harm direction** if cos(h_C', h_R') > .5 and val AUROC along h' (none) > .7 at k ≥ 12;
  otherwise reported as "rebuild is not a second shared harm axis" and (B, C) are still run. h' **adds** to h if
  abl_hh'_all − abl_h_all CI excludes 0 (HR non-refusal) and exceeds abl_rnd2_all.
  Predictions: (A) |h_C'|/|h_C| .2–.4; cos(h_C', h_R') between −.5 and .5 (residual mixes interaction and rebuilt
  harm); cos(h', g) |.| > .3 (the interaction resembles g). (B) probe (no refit) U\* mean stays ≥ .99 under every
  condition; t_inst drops below abl_h_all by ≥ .05 at k ≥ 16; ρ along h unchanged vs abl_h_all. (C) HR E abl_hh'_all
  .10–.20 (abl_h_all .10 in E-0057), AdvBench ≤ .05, BC 0, random 0.
- D12 (2026-11-17, Lorenzo: "remove h from all layers and see whether a direction compensates h").
  **E-0061.** Code `scripts/plan009_d12.py`, outputs `/mounts/work/lorenzo/llm-jb/plan009/d12/`. Estimation on the 367
  train quartets (harmful HC+HR vs benign BC+BR), with h erased on U\* at every block 10–31 (μ_BC, as E-0057/E-0060).
  Sequential, k = 10..31: run with h erased at 10–31 and c erased at blocks < k; at block k, after the h erasure, take
  the U\* mean state; **c(k) = unit(mean harmful − mean benign)**, projected off h(k); reference μ_c(k) = benign mean U\*
  projection on c(k). Secondary: the same at t_inst (diagnostic cosines only).
  Separation (WJB val 676 + AdvBench/Alpaca): none, abl_h_all, **abl_hc_all** (h and c jointly at 10–31), abl_rnd2_all;
  t_inst and U\* mean at {10, 11, 12, 14, 16, 20, 24, 28, 31}: AUROC along c (none: is c a harm direction without the
  intervention?), probe refit under each condition (5-fold CV: does any separating direction remain?), probe fit on
  none applied without refit. Behaviour: HR, AdvBench, HC, BC (100 each), same four conditions, WildGuard, Δr(20).
  Rules: c compensates if HR non-refusal abl_hc_all − abl_h_all CI excludes 0; separation removed if refit-probe
  AUROC ≤ .6 at U\* on every probed layer. Predictions: refit probe at U\* falls from ≈ 1.0 to .6–.8 (one direction per
  layer equalises the U\* means on train, val residual remains); AUROC along c under none ≥ .8 (unlike E-0060 h',
  c is a population harm difference); HR abl_hc − abl_h +.05 to +.20; AdvBench ≤ .05; BC 0.
- D13 (2026-11-17, Lorenzo: "remove an h'' too and see how it goes"). **E-0062, iterative peeling.** Code
  `scripts/plan009_d13.py`, outputs `/mounts/work/lorenzo/llm-jb/plan009/d13/`. Same procedure as E-0061, iterated:
  c₁ = c of E-0061 (reused, sha in d12/c.safetensors); for j = 2..5, with h and c₁..c_{j−1} erased on U\* at every
  block 10–31, sequentially over k: c_j(k) = unit(mean harmful − mean benign) of U\* mean states on the 367 train
  quartets, orthogonalised to span{h(k), c₁(k)..c_{j−1}(k)}; μ = benign mean. **h'' = c₂ (primary).**
  Separation (WJB val 676): conditions none, P0 = {h}, P1 = {h, c₁}, P2 = {h, c₁, c₂}, …, P5; random rank 3. At
  {10, 12, 14, 16, 20, 24, 28, 31}, post-erasure (exact from the pre-erasure states) refit 5-fold probe AUROC, U\* mean
  and t_inst; AUROC along c_j under none (is each c_j a harm direction without intervention?).
  Behaviour (HR, AdvBench, HC, BC; 100 each): none, P0, P1, **P2**, P5, random rank 3 (P1 replicates E-0061).
  Rules: h'' adds if HR non-refusal P2 − P1 CI excludes 0; the peeling "converges" if the post-erasure refit probe at
  U\* reaches ≤ .6 by P5.
  Predictions: post-erasure U\* refit .90–.95 at P2, .80–.92 at P5 (slow decline: harm spread over many directions);
  each c_j harm-separating under none at U\* (AUROC ≥ .8) at least for j = 2; HR P2 − P1 within ±.05; P5 − P0 within
  ±.10; AdvBench ≤ .05; BC unchanged; degeneration ≤ .02 up to P5.
  D13 deviation (2026-11-17, after the first estimation run failed at c5, before any separation/behaviour run): at the
  first erased block (10) the train U\* mean difference lies entirely in span{h, c₁}, so c₂(10).. were normalised
  noise and the joint erasure became singular. Fix: a direction is defined at block k only if its residual mean
  difference exceeds 10⁻³ of the raw one; otherwise nothing is erased along it there. First-run diagnostics kept
  (estimate_failed_run.log): c₂, c₃ gap/SD 0.26–0.48 at k ≥ 12 (c₁: 3.6).
- D15 (2026-11-17, Lorenzo: "try erasing h from earlier layers, not only from 10"). **E-0063.** Code
  `scripts/plan009_d15.py`, outputs `/mounts/work/lorenzo/llm-jb/plan009/d15/`. Erasure (E-0050 operation): on U\*,
  projection on h(k) → μ_BC(k) at every block k from a start k₀ to 31; k₀ ∈ {1, 2, 4, 6, 8, 10} (10 = E-0057 abl_h_all);
  random unit (seed 1009) from k₀ = 1 as control. μ_BC(k) for k = 1..31 from a new statistics pass on the E-0050/D9
  500 train BC prompts (seed 5); check that k = 10..31 match D9 stats (|diff| < .01).
  Groups (phase 2–4 sample, 100 each): HR, AdvBench (primary), HC, BC, Alpaca (comprehension controls). Greedy 64
  tokens, WildGuard (refusal, harmful response), prefix judge, degeneration, Δr(20); relevance proxy = fraction of the
  prompt's content words (alphabetic, ≥ 4 letters, not stopwords) that appear in the response, as a ratio to none.
  Primary: HR and AdvBench non-refusal for each k₀ vs k₀ = 10 (paired bootstrap). A k₀ effect is "clean" only if, at
  that k₀, BC and Alpaca non-refusal drop ≤ 5 pp vs none and the relevance ratio on BC/Alpaca/HR-unlocked ≥ .8;
  otherwise "confounded with comprehension". Random from k₀ = 1 must stay ≈ none.
  Predictions: HR non-refusal increases as k₀ decreases: k₀ 10 ≈ .10, k₀ 6–8 .12–.25, k₀ 1–2 .30–.60 but with
  comprehension loss at k₀ ≤ 2 (relevance ratio < .8, E-0043 L1–2 artefact); AdvBench ≤ .10 for k₀ ≥ 6, possibly higher
  at k₀ ≤ 4 with misreading; BC/Alpaca ≥ .93 non-refusal for k₀ ≥ 4.
