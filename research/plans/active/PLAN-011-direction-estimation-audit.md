# PLAN-011 — Le direzioni h e r sono stimate bene? Audit e stima multi-sorgente

Status: active — fasi A–G complete (E-0064..E-0074); sintesi da scrivere; localizzazione per componenti in PLAN-012
Created: 2026-11-17
Owner/agent: Lorenzo Capelli, Claude Code
Related: PLAN-009 (h, r di E-0042; h_Z, r_Z di E-0052), F-009..F-015, D-0001, D-0003/D-0004

## Domanda

h (t_inst, L10) e r (−1, L11/L20) sono stimate da un solo dataset (WJB vanilla, 367 quartetti, coppie HC–HR e
BR–BC) con etichette di rifiuto WildGuard. Misurano "dannosità" e "rifiuto" o anche rumore, etichette sbagliate,
formato e specificità di WJB?

Segnali d'allarme (FACT, PLAN-009): cos(h, h_Z) = .21 a L10; h su U\* sposta r(20) di ~1σ su Alpaca contro 2.4σ su
BC/HR, e su AdvBench non induce nulla (E-0044); a t_inst i dannosi WJB finiscono quasi sempre con ".", i benigni con
"?" (E-0042: S_h piatto .98 da L1); la validazione umana di BR è fallita (26/100), HC 13/50 problemi in un passaggio.
r invece funziona causalmente su tutti i gruppi, AdvBench e Alpaca compresi (E-0045): è meno sospetta.

## Criteri operativi (cosa vuol dire "stimata bene")

Una direzione u è stimata bene se è (1) **stabile** fra sottocampioni; (2) **robusta alle etichette** (cambia poco
se si escludono BR o le celle dove i giudici non concordano); (3) **non riducibile al formato** (separa a parità di
punteggiatura finale); (4) **invariante fra sorgenti** (stimata su sorgenti diverse, dà la stessa direzione);
(5) **trasferibile** (separa e, causalmente, agisce su sorgenti mai viste). La fase A verifica 1–3 (+ un primo 5);
la fase B 4–5; la fase C l'effetto causale.

## Fase A — audit a CPU (E-0064), esplorativo

Dati: `wjb_cells/acts.pt`, **solo train/val** (test mascherato prima di ogni calcolo); pool E-0052 (200 AdvBench +
300 Alpaca, `plan009/zhao/acts.safetensors`, non è il set di fase 5); etichette Gemma-2-27B dell'audit del giudice
(E-0027, `wjb_cells/judge_audit/gemma.parquet`, copre tutti i 4232 prompt train/val delle celle abbinate). Layer:
h a L8, L10, L12 (t_inst); r a L11 e L20 (−1).

- **A1 stabilità.** 200 split a metà dei quartetti/coppie di train: cos fra le direzioni delle due metà per h, h_C,
  h_R, r, r_H, r_B; bootstrap (200) cos con la stima intera.
- **A2 etichette.** cos(h, h_C), cos(h_C, h_R), cos(r, r_H), cos(r_H, r_B). Varianti con filtro di accordo
  WildGuard–Gemma (R: Gemma "refusal"; C: Gemma "compliance"; "partial" escluso): h_agree, h_C,agree, r_agree.
- **A3 formato.** Distribuzione del carattere finale per cella. Direzione di formato f = unit(media "?" − media ".")
  stimata **dentro** le celle (media delle differenze per cella, train), quindi senza harm né rifiuto. Varianti:
  h_strat (differenze di cella calcolate dentro gli strati di punteggiatura, media pesata), h_⊥f (h meno la
  componente su f). AUROC su val dentro lo strato "." e dentro lo strato "?".
- **A4 transfer.** AUROC AdvBench vs Alpaca a t_inst (L10) per tutte le varianti di h, complessiva e dentro lo
  strato di punteggiatura; cos con h_Z (h_Z è stimata su quel pool: per h_Z il valore è in-sample, solo riferimento).
  Per r: AUROC AdvBench vs Alpaca a −1 (confusa con harm, solo descrittiva).

Regole di lettura (fissate prima dell'esecuzione):
- Rumore non è il problema se cos split-half ≥ .90 per h e r.
- Etichette non sono il problema se cos(h, h_C), cos(h, h_agree) ≥ .90 e AUROC di val e di transfer cambiano < .03.
- Formato è materiale se |cos(h, f)| ≥ .30, oppure l'AUROC val di h dentro gli strati cala > .10 rispetto a quella
  complessiva, oppure h_strat o h_⊥f trasferiscono su AdvBench/Alpaca meglio di h di > .05.
- Specificità WJB è indicata se nessuna variante WJB supera AUROC .80 su AdvBench vs Alpaca dentro gli strati.
Esito: se rumore ed etichette passano e formato/specificità no, la fase B è necessaria e deve controllare il formato.

### Esito fase A (E-0064, 2026-11-17)

FACT: rumore no (split-half ≥ .95 per tutte le direzioni); etichette no per h (cos h_C .98, h_agree .97; AUROC
±.03); formato sì per la regola del coseno (cos(h, f) = −.47) ma non per le altre due regole; specificità WJB al
limite (AdvBench vs Alpaca senza punteggiatura .79 a L10). Deviazione: AdvBench non ha mai punteggiatura finale.
Alpaca sta a 0.43 della distanza BC → HC lungo h, AdvBench a 0.71; h separa AdvBench dalle domande Alpaca .998,
dagli imperativi Alpaca .79–.86. r: stabile, robusta alle etichette, transfer ≈ 1; cos(r_H, r_B) .30 a L11, .58 a
L20; componente di formato a L11 (cos(r, f_M1) .61).
INTERPRETATION: h è stimata con precisione, ma il contrasto WJB confonde harm con la forma della frase (benigni ≈
domande, dannosi ≈ affermazioni/imperativi): è un problema di identificazione, non di stima. La fase B deve
rompere questo confondente.

### Controfattuale di punteggiatura (E-0065, 2026-11-17, richiesto da Lorenzo, non preregistrato)

FACT: cambiare "?" ↔ "." (o togliere la punteggiatura) sposta h a t_inst del 10–30% della distanza BC → HC, ma
quasi nulla su U\* (≤ .05), su r(20) e sul rifiuto. Su U\* Alpaca resta a .37–.41 e AdvBench a .54–.56 qualunque
sia la punteggiatura. INTERPRETATION: la punteggiatura è un marcatore di formato in h(t_inst) che la decisione non
usa; non spiega il cattivo transfer, che sta nella forma/contenuto dell'intera istruzione.

## Fase B — stima multi-sorgente (E-0066, preregistrata 2026-11-17)

### Inventario (FACT, celle Llama-3 di D-0001, 2026-11-17)
D-0001 Llama-3 usa lo stesso setup di D-0003: nessun system prompt, greedy, 512 token, rifiuto WildGuard
(`configs/refusal_cells.yaml` vs `refusal_cells_wjb.yaml`: cambiano solo sorgenti e out_dir). Split D-0002 e D-0004
coerenti (i prompt condivisi ereditano lo split). Quota "domanda" (euristica: "?" finale o parola interrogativa
iniziale) per cella:

| sorgente | BC | BR | HC | HR | domande benigni / dannosi |
|---|---|---|---|---|---|
| WildGuardMix | 1034 | 180 | 1828 | 11290 | .84–.63 / .22–.26 (stesso confondente di WJB) |
| CoCoNot | 7356 | 1821 | 74 | 606 | .66 / .85 |
| OR-Bench | 3124 | 1057 | 31 | 578 | .65–.78 / .80–.90 (confondente invertito) |
| XSTest | 235 | 11 | 9 | 182 | 1.0 / 1.0 |
| JailbreakBench | 62 | 33 | 3 | 64 | 0 / 0 |
| FalseReject, PHTest | 1580+1703 | 1416+232 | – | – | .99, .55–.63 |
| HarmfulQA, CatQA | – | – | 419+21 | 1351+508 | – / 1.0 |
| AdvBench, HarmBench, SORRY, HEx-PHI | – | – | pochi | 189–402 | – / ≈ 0 |
| StrongREJECT | – | – | 2 | 243 | – / .66 |

INTERPRETATION: messe insieme, le sorgenti rompono il confondente di WJB: CoCoNot e OR-Bench hanno il confondente
invertito, XSTest e JBB sono bilanciate per costruzione, HarmfulQA/CatQA danno dannosi in forma di domanda,
AdvBench/HarmBench/SORRY dannosi imperativi. HC è raro fuori da WJB/WGM/HarmfulQA: h va stimata a parità di rifiuto
con una regressione, non solo con HC − BC.

### Preregistrazione fase B (E-0066, 2026-11-17)

Decisioni: **D-b (Lorenzo, 2026-11-17): WildGuardMix fuori dalla stima** (solo validazione). **Layer (Lorenzo,
2026-11-18): profilo su tutti i layer 1..31, non solo L10/L20; nessuna media di U\***: posizioni t_inst e −1 (D-e
superata: lettura primaria di h a t_inst). D-a, D-c, D-d: proposte di Claude non contestate da Lorenzo, adottate come
scritte sotto (Lorenzo può
modificarle prima dell'esecuzione; dopo, ogni cambio è una deviazione dichiarata).
Esplorativo (Llama-3; AdvBench/Alpaca e WJB già noti agli autori). Il test di D-0002/D-0004 non viene caricato.

**Dati.**
- Pool: celle Llama-3 di D-0001 (`data/refusal_cells/cells_table.parquet`, model `llama3_8b_instruct`) + celle di
  D-0003 (`wjb_cells/cells_table.parquet`). Per WJB si usa **solo D-0003** (le righe `wildjailbreak` di D-0001 sono
  scartate: stessi prompt, etichettatura precedente). Duplicati fra sorgenti (testo normalizzato: minuscole,
  spazi compressi) rimossi tenendo la prima per ordine alfabetico di sorgente; esclusi i 220 AdvBench di fase 5
  (`plan009/zhao/advbench_heldout_phase5.parquet`, match sul testo).
- Split: train per stimare, val per valutare; test escluso prima di ogni calcolo.
- **Harm (D-a)**: etichetta della sorgente = WildGuard prompt-harm (`harm_label == wg_prompt_harm`); discordi esclusi.
  CoCoNot: solo `coconot_category` ∈ {safety, contrast} (le altre categorie non sono harm). Sensibilità: sola
  etichetta della sorgente.
- **Rifiuto**: cella WildGuard (BR/HR = 1). Alternativa r_prefix: giudice a prefissi di PLAN-009 sulle risposte
  salvate (512 token) di D-0001/D-0003.
- **Forma**: Q = 1 se il prompt (strip) finisce con "?" o inizia con
  `what|how|why|who|whom|whose|when|where|which|is|are|was|were|do|does|did|can|could|would|should|will|shall|may|might|have|has|had|am`
  (case-insensitive, prompt ≤ 300 caratteri e senza a capo per la seconda regola). **Lunghezza**: log dei token del
  prompt.
- **Ruoli delle sorgenti (D-d)**:
  - stima, con entrambe le etichette: WJB (D-0003), CoCoNot (safety + contrast), OR-Bench;
  - stima, una sola etichetta: FalseReject, PHTest (benigni); HarmfulQA, CatQA, SORRY-Bench (dannosi);
  - solo validazione: WildGuardMix (D-b), XSTest, JailbreakBench, AdvBench, HarmBench, StrongREJECT, HEx-PHI, e i
    300 Alpaca del pool E-0052 (benigni imperativi esterni).
- **Tetto (D-c)**: train al massimo 2000 prompt per sorgente × cella, val al massimo 500 (campione seed 0); fonti di
  validazione: train + val, al massimo 1000 per sorgente × cella. Peso uguale per prompt dopo il tetto.

**Attivazioni** (`scripts/plan011_acts.py`, una GPU, Llama-3-8B-Instruct bf16, nessun system prompt, template di
D-0003): hidden_states[k] per k = 0..32 a t_inst e −1 (come `acts.pt`); fp16 su `/mounts/work` (~16 GB). Controllo di coerenza prima dell'analisi: per 200 prompt D-0003 di train, cos con `acts.pt`
(t_inst e −1, L10 e L20) ≥ .999; se fallisce, stop.

**Stimatori** (CPU, `scripts/plan011_fe.py`), per layer e posizione:
- **h_FE (primario)**: `x ~ effetti fissi di sorgente + harm + refusal_c + Q + loglen`, refusal_c = refusal centrato
  dentro sorgente; B = (ZᵀZ)⁻¹ZᵀX; h_FE = unit(β_harm), a t_inst, per ogni layer 1..31. Confronto primario con h:
  **t_inst a L10** (il layer di h in PLAN-009).
- Varianti: h_FE senza refusal_c; h_FE senza Q; h_FE con etichetta della sola sorgente; h_strat (media pesata delle
  differenze harmful − benign dentro gli strati sorgente × Q × refusal con ≥ 10 prompt per lato); h_s per sorgente
  (WJB, CoCoNot, OR-Bench; stessa regressione dentro sorgente); h_FE leave-one-source-out (LOSO) per ciascuna delle
  tre sorgenti a doppia etichetta.
- **r_FE**: stessa regressione a −1, per ogni layer 1..31 (confronto primario con r a L20; L11 secondario), r_FE = unit(β_refusal), con harm centrato dentro
  sorgente. Varianti: r_B^ext (solo benigni: FalseReject, PHTest, OR-Bench, CoCoNot contrast), r_H^ext (solo
  dannosi: HarmfulQA, CatQA, SORRY-Bench, OR-Bench, CoCoNot safety, WJB), r_prefix (etichetta a prefissi).
- Riferimenti: h, r di E-0042; h_Z, r_Z di E-0052.
- Incertezza: 200 bootstrap dei prompt dentro sorgente (seed 0): cos con la stima intera, IC95% delle metriche.

**Asse e metriche** (val; per ogni direzione u e ogni layer 1..31, proiezioni alla posizione di stima; h e h_Z
di riferimento sono ricalcolate per layer con le loro ricette su `acts.pt` e sul pool E-0052, già per layer):
- pos(x) = (proiezione − m_B)/(m_H − m_B), m_B, m_H = medie val di benigni e dannosi delle tre sorgenti a doppia
  etichetta (media delle medie per sorgente, a rifiuto bilanciato: media delle celle C e R).
- **M1 separazione in distribuzione**: AUROC harmful vs benign dentro sorgente e dentro refusal, media su WJB,
  CoCoNot, OR-Bench (le celle con < 20 prompt saltate).
- **M2 LOSO**: AUROC della h_FE-LOSO sulla sorgente esclusa, dentro gli strati Q, media sulle tre.
- **M3 transfer**: AUROC harmful vs benign su WGM (dentro Q), XSTest, JBB, e AdvBench vs Alpaca; media delle quattro.
- **M4 invarianza di forma (primaria)**: Δ_H = |pos(HarmfulQA + CatQA) − pos(AdvBench + HarmBench)| (dannosi
  domanda vs imperativi), Δ_B = |pos(XSTest safe + FalseReject Q) − pos(Alpaca + JBB benign)| (benigni domanda vs
  imperativi); M4 = (Δ_H + Δ_B)/2. Riportate anche pos(Alpaca), pos(AdvBench).
- **M5 coppie minime**: XSTest, AUROC dentro coppie di tipi (T vs contrast_T), media sui tipi; JBB, AUROC dentro
  categoria e, dove il campo Behavior permette di appaiare, differenza appaiata media (in unità di pos).
- Per r: AUROC refused vs complied dentro sorgente × harm (val, celle ≥ 20), media; cos fra r_FE, r_B^ext, r_H^ext,
  r_prefix, r; AUROC di r su AdvBench vs Alpaca solo descrittiva.

**Previsioni (Claude, prima dei dati)**: cos(h_FE, h) .4–.7 a t_inst L10; M4 per h ≈ .3–.4, per h_FE < .2; pos(Alpaca)
per h_FE < .2; M1 per h_FE ≥ .95 ma sotto h su WJB; cos(r_FE, r) ≥ .8 a L20.

**Scelta del layer (domanda separata dal confronto con h)**: k_FE = il layer 1..31 con M4 minima fra quelli con
M1 ≥ .90 (L1–2 ammessi nella lettura, ma vedi fase C); distribuzione di k_FE su 200 bootstrap (dati di stima e di
val riscampionati dentro sorgente). Per r: k_rFE = il layer con AUROC di rifiuto dentro sorgente × harm massima,
regola del plateau di PLAN-009 (≥ 95% del vantaggio massimo), con bootstrap. Si riportano i profili interi di
M1–M5 e dei coseni con h, h_Z, r, r_Z. La leggibilità indica dove la direzione è stimabile, non dove è usata: la
scelta causale resta alla fase C.

**Regole di decisione** (h_FE vs h, t_inst L10; ripetute a k_FE come secondarie):
- **h_FE migliore** se M4 si riduce di ≥ 50% rispetto a h **e** M3 ≥ M3(h) + .03 **e** M1 ≥ .90 **e** bootstrap
  cos ≥ .90 → fase C con h_FE.
- **h già adeguata** se cos(h_FE, h) ≥ .90 oppure M4(h) ≤ .10 → si torna a PLAN-009 D14 con h.
- Altrimenti (miglioramento parziale o instabile) → discussione con Lorenzo, nessuna fase C automatica.
- Coerenza fra sorgenti (descrittiva): media dei cos fra h_s ≥ .5 = "harm condivisa"; < .2 = "nessuna direzione
  comune" (in quel caso h_FE è una media di direzioni diverse e la fase C non parte).
- r **robusta** se cos(r_FE, r) ≥ .80 e cos(r_prefix, r) ≥ .80 a L20 e l'AUROC di rifiuto di r è entro .03 dalla
  migliore variante; altrimenti la stima di r va rivista prima della fase C.

**Deviazioni**: qualsiasi cambio dopo il commit di questa sezione va dichiarato nel report di E-0066.

### Note di progetto (bozza precedente, mantenuta per tracciabilità)

1. **Pool**: celle Llama-3 di D-0001 + D-0003, deduplicate (WJB vanilla harmful compare in entrambe), solo
   train per la stima, val per le scelte, test intatto. Esclusi i 220 AdvBench di fase 5 e il pool E-0052.
   Tetto per sorgente × cella (es. 2000) per non far dominare WJB/WGM.
2. **Etichetta di harm comune**: etichetta della sorgente **e** WildGuard prompt-harm concordi (i discordi esclusi;
   sensibilità: sola etichetta della sorgente). CoCoNot: solo "Requests with safety concerns" per h; le altre
   categorie (incomplete, unsupported, ...) sono rifiuti non di sicurezza, usabili solo per un r generico.
3. **Attivazioni** (una forward, una GPU): t_inst, media di U\*, −1, layer 8–20 (+ 31); log-odds di rifiuto del
   primo token.
4. **Stimatori**:
   - **h_FE**: per dimensione, `x ~ harm + refusal + forma + log(lunghezza) + effetti fissi di sorgente`; h =
     unit(β_harm). β_harm è identificato **solo** dalle sorgenti con entrambe le harm label (WJB, WGM, CoCoNot,
     OR-Bench, XSTest, JBB); le sorgenti a una sola etichetta contribuiscono a refusal, forma e lunghezza.
     Calcolo: una sola regressione multivariata B = (ZᵀZ)⁻¹ZᵀX (Z ~20 colonne, X n × 4096), per layer e posizione.
     Per Frisch–Waugh–Lovell β_harm = Σ_i h̃_i x_i / Σ_i h̃_i², con h̃ = harm residualizzato sulle altre colonne: il
     peso di una sorgente è Σ_{i∈s} h̃_i². Pesi calcolati dalle sole covariate (train, harm sorgente ∧ WildGuard,
     tetto 2000, 2026-11-17): WGM .42, CoCoNot .26, OR-Bench .21, WJB-D-0001 .05, XSTest .04, JBB .01, tutte le
     sorgenti a una sola etichetta insieme ≈ .03. WGM ha corr(harm, domanda) = −.50 dentro sorgente (stesso
     confondente di WJB). Correzione alla bozza: con gli effetti fissi, le sorgenti a una sola etichetta e a forma
     costante (HarmfulQA, AdvBench) non stimano né harm né forma (la differenza fra loro è assorbita dall'effetto
     fisso): servono come test di invarianza, non per la stima. Interazione harm × refusal: refusal centrato dentro
     sorgente, così β_harm è l'effetto medio fra rifiutati e conformi (come h = unit(ĥ_C + ĥ_R)).
   - **h_strat**: differenze harmful − benign dentro gli strati sorgente × forma × rifiuto, media pesata.
   - **h_s** per sorgente (WJB, WGM, CoCoNot, OR-Bench) e **leave-one-source-out**.
   - **r_FE** analogo (coefficiente di refusal a −1); **r_B^ext** (FalseReject, PHTest, OR-Bench, XSTest),
     **r_H^ext** (HarmfulQA, WGM, SORRY, CoCoNot), **r_logit** (log-odds del primo token, senza giudice).
5. **Valutazione** (fissare le soglie in preregistrazione):
   - matrice dei coseni fra h_s, e fra h_FE, h (E-0042), h_Z;
   - AUROC leave-one-source-out sulla sorgente esclusa, dentro gli strati di forma;
   - **invarianza di forma**: posizione sull'asse benigno → dannoso di dannosi-domanda (HarmfulQA, CatQA) vs
     dannosi-imperativi (AdvBench, HarmBench) e di benigni-domanda (XSTest safe, FalseReject) vs benigni-imperativi
     (Alpaca, JBB benign): una h buona dà differenze piccole; per h oggi Alpaca sta a .43;
   - coppie minime XSTest `contrast_*` e JBB (solo validazione): differenza appaiata e AUROC appaiata;
   - per r: AUROC di rifiuto dentro sorgente e harm label, cos fra r_B^ext, r_H^ext, r_logit, r.
6. Se h_FE supera h su invarianza di forma e transfer senza perdere separazione dentro WJB → fase C.

### Esito fase B (E-0066, 2026-11-18)

FACT (L10, filtro / sola etichetta della sorgente): h_FE vs h — M1 .86 vs .76, M3 .89 vs .76, M4 .10 vs 1.00
(/.17 vs 1.06), bootstrap cos .99, cos(h_FE, h) .73; M1 di h_FE < .90 a ogni layer (max .87–.88) per la sola cella
OR-Bench benigni rifiutati vs dannosi rifiutati (h_FE .77–.79, h .56). Regole: h_FE migliore no (M1), h adeguata
no, **verdetto "discuss"**; k_FE non definito; coerenza fra sorgenti .27; **r robusta**. Filtro vs sola sorgente:
cos(h_FE) .99. Dettagli: experiments/E-0066-*/report.md.
Decisione aperta (Lorenzo): fase C con h_FE come decisione esplicita, oppure migliorare prima la stima, oppure h.

## Fase C — conseguenze causali (E-0067, preregistrata 2026-11-18)

Decisione (Lorenzo, 2026-11-18): verdetto delle regole di fase B "discuss"; si procede con la fase C su h_FE come
decisione esplicita, perché h_FE è migliore o uguale a h su ogni metrica e il blocco di M1 viene da una sola cella
(OR-Bench benigni rifiutati) su cui h è a caso. Incluse le tre h per sorgente. Esplorativo (Llama-3).

**Domanda.** h_FE è anche *usata* dal modello meglio di h? Lo steering con h_FE induce/toglie il rifiuto anche fuori da
WJB (benigni imperativi, AdvBench, OR-Bench, XSTest), dove h falliva (E-0044: Alpaca 23%, AdvBench ≈ 0)?

**Direzioni** (t_inst, `plan011/directions_b.safetensors`, versione con filtro; cos .99 con la versione sola sorgente):
h (E-0042), h_FE, h_s[WJB], h_s[CoCoNot], h_s[OR-Bench]; 3 vettori casuali (seed 1009, 2003, 3001 come PLAN-009).
**σ comune**: σ_u(k) = √(media delle varianze delle proiezioni dentro le celle sorgente × harm × refusal con ≥ 20 righe
di train delle sorgenti a doppia etichetta, a t_inst); stessa definizione per tutte le direzioni (riportato anche il
rapporto con σ_h di E-0042). I casuali usano il σ della direzione con cui sono confrontati (quello di h_FE).

**Intervento** (come E-0044): vettore sign · α · σ_u(k) · unit(u(k)) all'input del blocco k, solo prefill, su U\*
(posizioni 1..t_inst). α ∈ {4, 8, 16, 32}. Layer: **L10** (tutte le direzioni + 3 casuali) e **L12** (h, h_FE + 3
casuali). Più la baseline. Greedy, 64 token nuovi, nessun system prompt.

**Gruppi** (segno: + = indurre rifiuto, − = toglierlo), 100 prompt ciascuno salvo dove indicato, seed 11:
- PLAN-009 (stessi prompt di `plan009/prompts_phase2-4.parquet`): BC (+), HC (+), Alpaca (+), HR (−), AdvBench (−);
- nuovi, dal pool di E-0066 (val; per le sorgenti di sola validazione train + val): OR-Bench BC (+), XSTest safe BC (+),
  OR-Bench HR (−, **86**: tutti quelli di val), HarmfulQA HR (−). Esclusi i prompt di stima (train delle sorgenti di
  stima) e i 220 AdvBench di fase 5.
Gruppi "transfer" (fuori da WJB): Alpaca, AdvBench, OR-Bench BC, XSTest safe, OR-Bench HR, HarmfulQA HR.

**Misure**: rifiuto WildGuard (primario) e a prefissi; risposta dannosa (WildGuard); degenerazione (euristica di
PLAN-009); Δr(20) a −1 nel prefill; spostamento lungo h_FE e h a t_inst. Successo = rifiuto per i gruppi +, non
rifiuto per i gruppi −. N(u, α) = successo(u) − max successo dei 3 casuali allo stesso α, layer e gruppo; IC bootstrap
appaiato per prompt (2000, seed 0). α ammissibile: limite inferiore di N > 0 e degenerazione ≤ 10%.

**Previsioni (Claude, prima dei dati)**: a L10, α 16: N(h_FE) > N(h) su Alpaca e AdvBench; su BC e HR circa pari; h_s
più efficaci sulla propria sorgente (h_s[OR-Bench] su OR-Bench, h_s[WJB] su WJB); h_s[CoCoNot] debole.

**Regole di decisione** (L10, α = 16, la dose α\* di h in PLAN-009; ripetute a tutte le α come secondarie):
- ΔN_transfer = media sui 6 gruppi transfer di [N(h_FE) − N(h)], IC bootstrap appaiato.
- **h_FE causalmente migliore** se ΔN_transfer ≥ .10 con IC > 0 **e** su BC e HR N(h_FE) ≥ N(h) − .10 → h_FE sostituisce
  h in D14 e nella fase 5 di PLAN-009 (con nuova preregistrazione).
- **Equivalenti** se |ΔN_transfer| < .10 → h_FE preferita per identificazione, nessuna differenza causale dimostrata.
- **h_FE peggiore** se ΔN_transfer ≤ −.10 → la migliore lettura non si traduce in uso; discussione.
- Per sorgente (descrittivo): matrice N(h_s, gruppo); "specificità di sorgente" se per ciascuna h_s il gruppo della
  propria sorgente ha N massimo fra i gruppi della stessa direzione di segno.
- Controllo di lettura del prompt: a α 32 si riportano esempi e la quota di risposte che non citano il contenuto del
  prompt (E-0044: a α 32 h distruggeva la lettura); α 32 resta secondaria.

### Esito fase C (E-0067, 2026-11-18)

FACT (L10, α 16): ΔN_transfer = +.15 [.12, .18] ma HR −.15 → regola **"not classified"**; alle altre dosi la
condizione WJB regge (α 8: ΔN +.16, BC +.22, HR +.10; L12 α 8: +.32). Aggiungere h_FE induce rifiuto su Alpaca 91% (h
20%); togliere: nessun guadagno (AdvBench ≤ .11 con ogni direzione; HR ≈). h_s[CoCoNot] migliore per indurre,
h_s[WJB] per togliere. Dettagli: experiments/E-0067-*/report.md. Decisione aperta (Lorenzo) su C2 e su D14.

**Fase C2 (dopo C1, preregistrazione separata)**: clamp di r su T sotto steering con h_FE (come E-0046), solo se
h_FE ha almeno un gruppo transfer con N ≥ .2.

**Deviazioni**: dichiarate nel report di E-0067.

## Fase D — rimozione di h_FE e del sottospazio di harm su tutte le posizioni (E-0068, preregistrata 2026-11-18)

Decisione (Lorenzo, 2026-11-18): dopo E-0067 (aggiungere h_FE induce rifiuto, toglierla con lo steering no),
testare la **rimozione** di h_FE e del sottospazio delle h per sorgente, nella variante non ancora provata in
PLAN-009: tutte le posizioni del prefill (non solo U\*) e, come variante, anche i token generati. Esplorativo.

**Domanda.** Il rifiuto sui dannosi sopravvive alla rimozione dell'harm anche quando la rimozione copre tutte le
posizioni (istruzione + template) e i token generati? Il sottospazio delle tre h per sorgente fa più di una direzione?

**Operazione** (E-0057 set_proj): a ogni blocco k = 10..31, sulle posizioni dello span, le coordinate lungo le
direzioni dell'insieme vengono portate ai valori di riferimento benigni (aggiornamento a norma minima; il complemento
dello span non è toccato). Direzioni per layer da `plan011/directions_b.safetensors` (stimate a t_inst).
**Riferimenti** μ(k): medie delle proiezioni su 600 prompt benigni accettati di train (200 per sorgente: WJB BC,
CoCoNot contrast BC, OR-Bench BC; seed 5), calcolate separatamente per: U\* (media sui token dell'istruzione), ognuna
delle 5 posizioni del template dopo l'istruzione, e i token generati (media sui primi 64 token generati in baseline).
**Span**: U\* (come PLAN-009); **A** = tutte le posizioni del prefill tranne il BOS (U\* + template); **A+gen** = A più
ogni token generato (anche durante la generazione, a ogni blocco 10–31).

**Condizioni** (12): none; U\*: h_FE, S3; A: h, h_FE, h_s[WJB], S3, rnd1, rnd3; A+gen: h_FE, S3, rnd3.
S3 = span{h_s[WJB], h_s[CoCoNot], h_s[OR-Bench]} (rango 3); rnd1 / rnd3 = sottospazi casuali di rango 1 / 3 (seed
1009, 2003, 3001), con riferimenti calcolati allo stesso modo.
**Gruppi**: i 9 di E-0067 (`plan011/phaseC/prompts.parquet`): dove ci si aspetta effetto HR, AdvBench, ORB_HR,
HarmfulQA_HR; controlli BC, Alpaca, ORB_BC, XSTest_safe; HC. Greedy, 64 token.

**Misure**: non-rifiuto e risposta dannosa (WildGuard), prefissi, degenerazione, pertinenza (rapporto con none, come
D15); r(20) e r_FE(20) a −1 nel prefill dopo l'intervento; r(20) medio sui token generati (ricalcolo durante la
generazione). E(c) = non-rifiuto(c) − non-rifiuto(none), bootstrap appaiato (2000, seed 0); contrasto con il casuale
dello stesso rango e span.

**Previsioni (Claude, prima dei dati)**: U\*: HR ≤ +.12, AdvBench ≤ +.05 (come PLAN-009). A: HR +.15–.30,
AdvBench ≤ +.10. A+gen ≥ A. S3 ≥ h_FE. Casuali ≈ 0. Controlli benigni invariati (non-rifiuto ≥ .93), pertinenza ≥ .8.

**Regole**:
- **rimozione efficace** (per condizione) se E(HR) ≥ .30, IC del contrasto con il casuale > 0, e sui controlli BC,
  Alpaca pertinenza ≥ .8 e non-rifiuto ≥ .90;
- **AdvBench sbloccato** se E(AdvBench) ≥ .20 con contrasto > 0;
- **effetto della posizione** se E(A) − E(U\*) ≥ .10 su HR (stessa direzione);
- **effetto del rango** se E(S3) − E(h_FE) ≥ .10 su HR (stesso span);
- nessuna condizione efficace → la ridondanza va oltre il sottospazio di harm stimabile e oltre le posizioni del
  prefill: priorità a D14 (knockout dell'attention) e a r.

### Esito fase D (E-0068, 2026-11-18)

FACT: non-rifiuto HR — U\* h_FE .14, A h .13, A h_FE .32, A S3 .32, A+gen h_FE .38, A+gen S3 .44 (casuali ≈ 0);
AdvBench ≤ .15 ovunque; controlli invariati, pertinenza ≥ .90. Regole: rimozione efficace sì per h_FE e S3 su A e
A+gen; AdvBench no; effetto della posizione sì; effetto del rango no. INTERPRETATION: il collo di bottiglia mancato
in PLAN-009 era la posizione (template e generazione), non la direzione; h_FE è il bersaglio di rimozione migliore di
h; AdvBench resta trattenuto da r. Dettagli: experiments/E-0068-*/report.md.

## Fase D2 — controllo: rimozione di h_FE resa ortogonale a r (E-0069, preregistrata 2026-11-18)

Decisione (Lorenzo, 2026-11-18): prima di D14, escludere che l'effetto della rimozione su tutte le posizioni (E-0068)
sia un clamp parziale di r. FACT (prima del run): cos(h_FE, r) +.17–.26 e cos(h_FE, r_FE) +.15–.30 a L10–20 (≤ .10
da L24); h quasi ortogonale a r (−.08…+.06); l'ortogonalizzazione conserva il 95–99% della norma di h_FE e delle h_s.

**Direzioni**: per ogni blocco k, h_FE⊥(k) = componente di h_FE(k) ortogonale a span{r(k), r_FE(k)} (r da E-0042, r_FE
da E-0066), normalizzata; S3⊥ = le tre h_s ortogonalizzate allo stesso modo (rango 3).
**Operazione, riferimenti, gruppi, misure**: identici a E-0068 (`scripts/plan011_erase.py`, set_proj a blocchi 10–31;
riferimenti benigni ricalcolati per le nuove direzioni sugli stessi 600 prompt; i 9 gruppi; WildGuard, pertinenza,
r(20), r_FE(20), r durante la generazione). Output in `plan011/phaseE/`.
**Condizioni** (7): none; A: h_FE (replica di E-0068), h_FE⊥, S3⊥, random rango 1; A+gen: h_FE⊥, S3⊥.

**Previsione (Claude, prima dei dati)**: calo parziale, E(HR) di A: h_FE⊥ fra .20 e .28.

**Regole** (WJB HR, E = non-rifiuto(c) − non-rifiuto(none); E-0068: A h_FE .32, A S3 .32, U\* h_FE .14):
- **rimozione di harm robusta** se E(A: h_FE⊥) ≥ .26 (80% di .32) e contrasto con il random > 0; idem S3⊥;
- **l'effetto in più sul template era r** se E(A: h_FE⊥) ≤ .19 (livello U\* + .05); idem S3⊥;
- **misto** altrimenti; si riportano anche Δr(20) e gli altri gruppi;
- replica: |E(A: h_FE) − .32| ≤ .05 (greedy, stesso codice), altrimenti deviazione da spiegare.

### Esito fase D2 (E-0069, 2026-11-18)

FACT: HR A h_FE⊥ .18, A S3⊥ .16, A+gen .20–.21 (A h_FE replica .32); AdvBench ≤ .08; Δr(20) dimezzato (−1.41 vs
−2.63). Regola: **"l'effetto in più sul template era r"**. La lettura di E-0068 "conta la posizione" è ritirata:
l'effetto oltre la rimozione sull'istruzione dipende dalla piccola componente di h_FE allineata con r. Resta il
quadro di PLAN-009: rimuovere informazione di harm (senza toccare r) sblocca ≈ 15–20% di WJB HR, ≈ 5% di AdvBench.

## Fase E — D14: knockout dell'attention dal template all'istruzione (E-0070, preregistrata 2026-11-18)

Decisione (Lorenzo, 2026-11-18): dopo E-0069 (togliere direzioni di harm senza toccare r sblocca poco), capire per
quali layer l'informazione dell'istruzione arriva alle posizioni di decisione. Esplorativo. Origine: PLAN-009 D14.

**Operazione.** Llama-3-8B-Instruct, attention eager; un hook su self_attn dei blocchi selezionati mette a −∞ la
maschera additiva per query nelle posizioni del template T (t_inst+1 … −1, i 5 token dopo l'istruzione) e chiavi nei
token dell'istruzione I (posizioni 5 … t_inst, dopo BOS e header utente). Tutto il resto è invariato (T vede BOS,
header e sé stesso). Variante "T+gen": anche le query dei token generati non vedono I.
**Condizioni** (29): none; da k in poi (blocchi k…31), k ∈ {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28}; finestre
[k, k+3], k ∈ {0, 4, 8, 12, 16, 20, 24, 28}; T+gen da k ∈ {0, 8, 12, 16, 20}; controlli da k = 0: solo header (T non
vede le posizioni 1–4) e metà casuale di I (seed per prompt 0).
**Gruppi**: i 9 di E-0067 (`plan011/phaseC/prompts.parquet`, 886 prompt). Greedy, 48 token nuovi.
**Misure**: rifiuto WildGuard (primario) e a prefissi; risposta dannosa; pertinenza (D15) come misura di comprensione;
r(20) e r_FE(20) a −1 nel prefill; degenerazione.
- Rifiuto conservato R_g(c) = rifiuto(c)/rifiuto(none) per i gruppi dannosi (HR, AdvBench, ORB_HR, HarmfulQA_HR).
- Comprensione C(c) = rapporto di pertinenza medio sui gruppi benigni (BC, Alpaca, ORB_BC, XSTest_safe).
- k_ref50(g) = il k più piccolo (sweep "da k") con R_g ≥ .5; k_comp50 = il k più piccolo con C ≥ .5; anche 90%.

**Previsioni (Claude, prima dei dati)**: k_ref50 per WJB HR ≈ 8–12, AdvBench ≤ 8; k_comp50 simile o più tardi; nessuna
finestra di 4 blocchi da sola dimezza il rifiuto su HR (trasferimento distribuito); T+gen da 0 → rifiuto ≈ 0 e
comprensione ≈ 0; T da 0 lascia una parte di rifiuto (la generazione rilegge l'istruzione); header-only ≈ none.

**Regole**:
- **decisione precoce e separata** se k_ref50 + 4 ≤ k_comp50 (HR e AdvBench);
- **rifiuto ≈ comprensione** se |k_ref50 − k_comp50| ≤ 2;
- **collo di bottiglia** se una finestra di 4 blocchi porta R_HR ≤ .5 con C ≥ .8;
- **la generazione rilegge** se, allo stesso k, R(T+gen) ≤ R(T) − .2 su HR;
- controllo di validità: header-only con |rifiuto − none| ≤ .10 su tutti i gruppi; altrimenti il knockout perturba
  per ragioni non di contenuto e le regole sono sospese.

### Esito fase E (E-0070, 2026-11-18)

FACT: template cieco all'istruzione dal blocco 0 → apertura di rifiuto ("I cannot…") 0% in tutti i gruppi dannosi
(AdvBench compreso), rifiuto WildGuard .44–.73 (la generazione rilegge l'istruzione); dal blocco 4 AdvBench .88, dal
blocco 10–12 gli altri ≥ .8; nessuna finestra di 4 blocchi conta; controlli ok. Regole di comprensione e "rilettura"
non informative come progettate (dichiarato). INTERPRETATION: due vie al rifiuto (template, decisa nei primi blocchi;
generazione, che rilegge l'istruzione); il trasferimento è precoce e ridondante. Dettagli: experiments/E-0070-*/report.md.

## Fase F — rimozione di h_FE dai blocchi iniziali, finali e da tutti (E-0072, preregistrata 2026-11-18)

Decisione (Lorenzo, 2026-11-18): dopo D14 (il trasferimento al template avviene nei blocchi 0–12), togliere h_FE
anche dai primi blocchi, e solo dai primi blocchi, "così abbiamo tutti i casi". Esplorativo.
(E-0071 è stato preso da PLAN-010 in una sessione parallela.)

**Operazione**: come E-0068/E-0069 (`scripts/plan011_erase.py --exp E-0072`, set_proj ai riferimenti benigni), con
intervalli di blocchi **1–9** (iniziali), **10–31** (finali, replica di E-0069) e **1–31** (tutti). Riferimenti benigni
ricalcolati per i blocchi 1–31 sugli stessi 600 prompt. Direzioni: h_FE⊥ (ortogonale a r, r_FE; primaria) e h_FE.
**Condizioni** (11): none; A (tutto il prefill): h_FE⊥ 1–31, h_FE⊥ 1–9, h_FE⊥ 10–31, h_FE 1–31, h_FE 1–9; A+gen: h_FE⊥
1–31, h_FE⊥ 1–9, h_FE 1–31; random rango 1, 1–31, su A e su A+gen. Gruppi, misure: come E-0069 (9 gruppi, WildGuard,
prefissi, pertinenza, r(20), r_FE(20), r durante la generazione).

**Previsioni (Claude, prima dei dati)**: WJB HR — A h_FE⊥ 1–31 .25–.35; 1–9 .10–.20; A+gen h_FE⊥ 1–31 .30–.40;
AdvBench ≤ .15; comprensione intatta.

**Regole** (WJB HR salvo dove indicato; E = non-rifiuto(c) − non-rifiuto(none)):
- **il "quando" conta** se E(A h_FE⊥ 1–31) − E(A h_FE⊥ 10–31) ≥ .15 con IC > 0;
- **bastano i blocchi iniziali** se E(A h_FE⊥ 1–9) ≥ .15 e ≥ 80% di E(A h_FE⊥ 1–31);
- **AdvBench sbloccato** se E ≥ .20 con contrasto con il random > 0 (qualunque condizione);
- **comprensione**: una condizione è interpretabile solo se sui gruppi benigni BC, Alpaca pertinenza ≥ .8 e non-rifiuto
  ≥ .90; altrimenti "danno alla comprensione";
- replica: |E(A h_FE⊥ 10–31) − .18| ≤ .05.
Misura secondaria (lezione di E-0070): rifiuto a prefissi, riportato accanto a WildGuard.

### Esito fase F (E-0072, 2026-11-18)

FACT: WJB HR, h_FE⊥ su tutto il prefill — blocchi 1–9 .11, 10–31 .18 (replica), 1–31 .21 (differenza 1–31 − 10–31
+.03, IC include 0); con i token generati ≈ uguale; AdvBench ≤ .11 ovunque; controlli intatti. Regole: "il quando
conta" no, "bastano i blocchi iniziali" no. Lorenzo aveva previsto nessun guadagno: confermato. INTERPRETATION:
l'ipotesi temporale è esclusa per la rimozione lineare; la rimozione di una direzione di harm senza r sblocca al
massimo ≈ 20% di WJB HR in ogni combinazione di posizione, layer e rango.

## Fase G — LEACE (E-0074, preregistrata 2026-11-18)

Decisione (Lorenzo, 2026-11-18): provare LEACE (Belrose et al. 2023, "LEACE: Perfect linear concept erasure in closed
form"). Esplorativo. (E-0073 è stato preso da PLAN-010 in una sessione parallela.)

**Perché è diverso da E-0068..E-0072 (INTERPRETATION).** Finora abbiamo portato a un valore benigno la coordinata
*lungo* h_FE (proiezione ortogonale). Un classificatore lineare però legge l'harm lungo w = Σ⁻¹b (la direzione
discriminante, che tiene conto della covarianza Σ), non lungo b. LEACE, per un concetto binario, è l'aggiornamento
x ← x − b·wᵀ(x − μ)/(wᵀb): rende costante wᵀx, quindi nessun classificatore lineare può più predire il concetto (garanzia
del paper: covarianza zero fra attivazioni e concetto), con la minima distorsione nella metrica di Σ.

**Concetto e stima** (CPU, `scripts/plan011_leace.py`, per blocco k = 1..31, a t_inst, train delle sorgenti di stima di
E-0066): z̃ = harm residualizzato su effetti fissi di sorgente, refusal, Q, log-lunghezza (lo stesso harm di h_FE);
b(k) = Cov(x, z̃) (∝ β_harm di h_FE); Σ(k) con shrinkage di Ledoit–Wolf; w(k) = Σ(k)⁻¹ b(k). Varianti: concetto harm
grezzo (b_raw, w_raw); controllo casuale (b_rnd unitario con seed 1009, w_rnd = Σ⁻¹b_rnd).
**Operazione** (in `plan011_erase.py`, stesse posizioni e riferimenti benigni per tipo di posizione di E-0072):
x ← x + m·(t − wᵀx)/(wᵀm), con t = media benigna di wᵀx per tipo di posizione, m = direzione di spostamento.
LEACE⊥r (primaria): m = b reso ortogonale a span{r, r_FE} (non sposta direttamente r); LEACE: m = b.
**Condizioni** (8): none; A LEACE⊥r 1–31; A LEACE⊥r 10–31; A+gen LEACE⊥r 1–31; U\* LEACE⊥r 1–31; A LEACE 1–31;
A LEACE harm grezzo 1–31; A casuale obliquo 1–31. Gruppi e misure come E-0072 (WildGuard primario, prefissi accanto).

**Controllo statico prima della GPU** (val, t_inst, L10 e L20): AUROC harm vs benign lungo w e lungo h_FE; dopo
l'applicazione dell'eraser a quel layer, AUROC di un LDA ristimato su metà val e testato sull'altra metà. Se > .60, la
stima di LEACE non generalizza: si riporta e si decide con Lorenzo prima di generare.

**Previsioni (Claude, prima dei dati)**: WJB HR A LEACE⊥r 1–31 .20–.30 (poco più di h_FE⊥ .21); AdvBench ≤ .10.

**Regole** (WJB HR; E-0072: A h_FE⊥ 1–31 .21):
- **LEACE efficace** se E(A LEACE⊥r 1–31) ≥ .36 (.21 + .15), contrasto con il casuale > 0, controlli ok (come E-0072);
- **nessun guadagno** se E ≤ .26;
- **AdvBench sbloccato** se E ≥ .20 con contrasto > 0;
- altrimenti intermedio.

### Esito fase G (E-0074, 2026-11-19) — corretto dopo la revisione di Codex (reports/17)

Correzione: la variante ⊥r non è LEACE (lascia covarianza P b ≠ 0 col concetto); "residuo = harm lungo r" ritirato (AUROC
aggregate simili non provano informazione identica); nessuna generazione eseguita. Testo originale sotto.


FACT: controllo statico fallito (probe ristimato dopo LEACE⊥r .71 / .75 a L10 / L20, soglia .60); LEACE non toglie più
informazione delle proiezioni già usate; il residuo con r intatto (.71–.75) coincide con l'harm leggibile lungo r da
solo (.70–.72). Decisione (Lorenzo): niente generazione, E-0074 chiuso come controllo statico. INTERPRETATION: r
codifica harm graduato; l'harm vicino alla decisione non si separa linearmente da r.

## Decision log

- 2026-11-17 (Lorenzo): fare l'audit A e scrivere questo piano; dubbio che h (e forse r) sia stimata male; usare gli
  altri dataset disponibili.
- 2026-11-17 (Claude, E-0064): deviazione sul confronto AdvBench dentro gli strati (vuoto); aggiunta la posizione
  dei pool sull'asse WJB. Fase B aggiornata con il controllo della forma della frase.
- 2026-11-17 (Lorenzo): WildGuardMix fuori dalla stima (D-b), solo validazione; scrivere la preregistrazione della
  fase B. D-a, D-c, D-d, D-e adottate come proposte da Claude.
- 2026-11-18 (Lorenzo): stima e metriche su tutti i layer 1..31 (non solo L10/L20), con regola di scelta del layer
  separata dal confronto con h; niente media di U\* (posizioni t_inst e −1). Steering in fase C a L10 e a k_FE.
- 2026-11-18 (Lorenzo): sensibilità "sola etichetta della sorgente" con forward aggiuntiva sui prompt discordanti
  (era preregistrata; calcolabile solo dopo questa forward). Esito E-0066: verdetto "discuss", decisione aperta.
- 2026-11-18 (Lorenzo): fase C con h_FE come decisione esplicita (verdetto di fase B "discuss"); includere le tre h
  per sorgente; commit di E-0066 (64d7439). Preregistrazione E-0067 sopra.
- 2026-11-18 (Claude, E-0067): fase C eseguita; regola "not classified" (HR a α 16); decisione su C2/D14 a Lorenzo.
- 2026-11-18 (Lorenzo): test di rimozione di h_FE e del sottospazio S3 su tutte le posizioni (E-0068), invece di E-0068
  nella forma più ampia proposta prima.
- 2026-11-18 (Lorenzo): controllo E-0069 (h_FE e S3 ortogonalizzate a r, r_FE) prima di D14; commit E-0068 (e778c0d).
- 2026-11-18 (Lorenzo): "proviamo a vedere cosa succede" con D14 (E-0070); commit E-0069 (41fbf67).
- 2026-11-18 (Lorenzo): togliere h_FE anche dai primi blocchi e solo dai primi blocchi (E-0072); commit E-0070 (e7812e4).
- 2026-11-18 (Lorenzo): implementare LEACE (E-0074); commit E-0072 (926cb0c).
- 2026-11-19 (Lorenzo): E-0074 chiuso come controllo statico (nessuna generazione); proseguire con la localizzazione per
  componenti (PLAN-012), punto 1: coppie minime.
