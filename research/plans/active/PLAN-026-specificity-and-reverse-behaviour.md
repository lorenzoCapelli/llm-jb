# PLAN-026 — Specificità di h⊥r (WP-C) e ramo inverso comportamentale a dose allineata

Status: active — approvato da Lorenzo 2026-12-06 ("procedi con i punti 1 e 2")
Created: 2026-12-06
Owner/agent: Lorenzo / Claude
Extends: PLAN-025 (sostituisce la sua WP-C; aggiunge la verifica comportamentale di α_r* prevista in E-0172 rule 1).
Traguardo: ACL 2027 via ARR, scadenza 4 gennaio 2027 (DECISION Lorenzo, 2026-12-06: venue).

## Decisioni (2026-12-06)
- DECISION (Lorenzo): il controllo S esce dai risultati. Conseguenze, fissate ora:
  - S non è nei contrasti di questo piano né in quelli di WP6. Il controllo del clamp di r resta D (spostamento uguale) più
    N1/N2.
  - E-0172 resta com'è (S era preregistrato e misurato): il risultato S va in appendice con una frase, non si cancella.
  - Wording: "il clamp di r attenua l'effetto più di controlli di pari spostamento"; **non** "r porta il segnale di harm"
    (senza S la lettura "r è solo una leva d'uscita del rifiuto" non è esclusa: va tra le limitazioni).

## Domande
1. **Specificità (WP-C):** una direzione che predice non-compliance **benigna**, costruita con la stessa ricetta di h⊥r,
   fa la stessa cosa (sposta r a valle, effetto sul rifiuto mediato da r)? Se sì, il fenomeno è "non-compliance in
   generale passa da r", non "harm passa da r".
2. **Ramo inverso a dose allineata (comportamento):** spingendo r con un effetto sul rifiuto pari a quello di h⊥r e tenendo
   fermo h⊥r, quanta parte dell'effetto sul rifiuto (risposte a 512 token, WildGuard) sparisce?

## Cosa c'è già (FACT)
- E-0168 B2: push_r (α 8) + clamp h⊥r, 512 token, WildGuard, 400 prompt EST: Mb_r −.01/.01/.00. **Ma** a α 8 la spinta di r
  è molto più forte di quella di h⊥r (D(push_r) .94/.87/.76 vs D(push_h) .51/.51/.45): vicino alla saturazione un clamp può
  ridurre i log-odds senza far cambiare la risposta, quindi ~0% può essere un effetto soffitto.
- E-0172: a α_r* 2/4/4 (allineata **sui log-odds**) il clamp di h⊥r toglie .08/.04/.04 dei log-odds. Manca il comportamento.
- WP-C: mai eseguito. Il pool contiene CoCoNot con categoria (incomplete, unsupported, indeterminate, humanizing, safety) e
  il contrast set rispondibile (src/llm_jb/data/cells.py:65).

## Esperimento A — ramo inverso comportamentale a dose allineata (GPU, sviluppo; ID alla preregistrazione)
Setup identico a E-0168 (stessi 400 prompt EST validation, blocchi 11/16/16, prefill-only, greedy, 512 token, WildGuard,
direzioni, σ, N1/N2), estendendo scripts/plan022_behav.py.
- A1 dose: push_r a α ∈ {1, 2, 3, 4, 6} (più α 8 da E-0168). **Regola:** α_r^beh = la dose con D(push_r) più vicina a
  D(push_h) di E-0168, purché entro ±.05 (in valore assoluto); altrimenti la più vicina, dichiarata come non allineata.
  Controllo per cella: nessuna cella con tasso di rifiuto sotto push_r a 0 o 1 (saturazione); se c'è, si riporta.
- A2 mediazione a α_r^beh: push_r, push_r+clampH, push_r+clampN1, push_r+clampN2, push_r+clampD (spostamento uguale al
  clamp di h⊥r, token per token e blocco per blocco, come in E-0172). Base e push_h rigenerati per coerenza.
- Esiti (per modello, bootstrap stratificato per cella, 2000):
  - A_r = D(push_r) − D(push_r+clampH) (attenuazione assoluta), Mb_r = A_r / D(push_r), gap vs max(N1, N2, D).
  - **EQUIVALENTE a zero** se l'IC 90% di A_r − A_D sta dentro ±.05 (TOST, margine fissato ora).
  - **MEDIAZIONE INVERSA PRESENTE** se il limite inferiore dell'IC 95% di A_r − A_D > 0.
  - Altrimenti **INCONCLUSIVO**.
  - Descrittivi: tassi per cella, log-odds della stessa generazione (per confronto con E-0172), degenerazione.
- Costo: ~10 condizioni × 400 prompt × 512 token per modello, circa quanto E-0168; una GPU per modello.

## Esperimento B — specificità con un comparatore di non-compliance benigna (WP-C)
### B0 — inventario e definizione (CPU)
- Contare per modello e split (train/val) i prompt CoCoNot delle 4 categorie benigne (incomplete, unsupported,
  indeterminate, humanizing; **esclusa** "safety", che è harm) e del contrast set, con lo stato di rifiuto baseline.
- Comparatore c: stessa ricetta di h⊥r con l'etichetta "categoria di non-compliance benigna" al posto di "fonte dannosa":
  differenza di medie **dentro lo stesso stato di rifiuto** (rifiutati vs rifiutati, eseguiti vs eseguiti), stesse posizioni
  e blocco, appaiamento per lunghezza e forma, poi ⊥ r. Mai "rifiutato vs eseguito" (reimparerebbe r, PLAN-024 WP-C).
- Varianti: c⊥r (primaria) e c⊥{r, h⊥r} (quello che resta di c fuori da h⊥r). Riportare cos(c⊥r, h⊥r).
- Se uno strato ha meno di ~50 prompt per lato: si stima solo sugli eseguiti, dichiarato.
- Validità (gate): c separa non-compliance benigna da contrast su prompt di sviluppo esclusi dalla stima (AUROC con IC). Se
  l'IC tocca .5 → **INCONCLUSIVO**, B1/B2 non partono. Nessun prompt della riserva E-0171.
### B1 — propagazione e log-odds (GPU, setup E-0172 su S1, 400 prompt)
- push_c a norma iniettata uguale a h⊥r (α 8σ dello stesso blocco) e piccola curva di dose; per ciascuna: spostamento di r a
  valle (come E-0162, vs le stesse direzioni casuali), effetto sui log-odds, clamp di r e clamp D.
- Il confronto è fatto due volte: (i) a norma uguale (primario), (ii) alla dose di c che dà lo stesso effetto sui
  log-odds senza clamp di push_h α 8 (sensibilità; se nessuna dose accettabile ci arriva → solo (i)).
### B2 — comportamento (GPU, setup E-0168, 400 EST, 512 token)
- push_c, push_c+clampR, push_c+clampD, alla dose di B1(ii) se esiste, altrimenti a norma uguale.
### Regole (fissate prima di B1)
- Per modello, con IC bootstrap; contrasti su attenuazione assoluta (A = effetto − effetto con clamp di r, meno lo stesso
  con D) e su spostamento di r.
- **SPECIFICO PER HARM:** a effetto totale allineato, A_h − A_c > 0 (limite inferiore) **oppure** c non sposta r oltre le
  direzioni casuali mentre h⊥r sì.
- **CONDIVISO:** c sposta r oltre le casuali e A_c ≥ .5·A_h (attenuazione mediata da r di grandezza simile). Esito
  pubblicabile: "direzioni che predicono non-compliance, dannosa o no, agiscono attraverso r"; specificità per harm fuori
  dal titolo.
- **INCONCLUSIVO:** gate fallito, nessuna dose allineabile, o IC che non decidono.
- Comunque vada, B entra nel paper (testo principale se CONDIVISO o SPECIFICO).

## Ordine e calendario (verso il 4 gennaio)
1. 6–7 dic: Lorenzo approva questo piano. Preregistrazione di A (rules qui sopra) e B0; commit.
2. 7–9 dic: A su GPU (una per modello, ≤ 4 GPU). In parallelo B0 su CPU.
3. 9–10 dic: report di A. Preregistrazione di B1/B2 dopo il gate di B0 (dosi e soglie congelate prima di leggere B1).
4. 10–14 dic: B1, poi B2. Report, aggiornamento F-### e di PROPOSAL.md.
5. Dopo: WP6 (PLAN-025) con i contrasti aggiornati: C4 vs D (senza S), C5' a α_r^beh con TOST, specificità se B è
   SPECIFICO o CONDIVISO.

## Kill / reframe
- A EQUIVALENTE → "il ramo inverso non passa da h⊥r nel comportamento a dose allineata" (in sviluppo; WP6 conferma).
- A MEDIAZIONE INVERSA PRESENTE → la tesi diventa mediazione bidirezionale sbilanciata; niente "asymmetric" senza quantità.
- B CONDIVISO → titolo senza harm-specificity; resta "orthogonal is not independent".

## Constraints
Solo split train/validation; la riserva E-0171 non si tocca. Una GPU per modello, al massimo metà delle 8 GPU
(scripts/pick_gpu.py). Dati in /mounts/work/lorenzo/llm-jb/plan026/. Nessun prompt o output in Git.

## Progress log
### 2026-12-06
- Piano scritto (Claude) su richiesta di Lorenzo: togliere S, testare la specificità, ramo inverso comportamentale.
- E-0173, E-0174, E-0175 eseguiti (report nelle rispettive cartelle). E-0175: INCONCLUSIVE (DOSE_NOT_MATCHED), c debole al blocco 16.
- Esperimento B' (E-0176), richiesto da Lorenzo: c era stata stimata e spinta solo al blocco scelto per h. Sweep di layer di
  c⊥r con il setup di E-0146 e la stessa regola di scelta, poi le regole di E-0175 al blocco di c se diverso da 16 (± 2).
  Regole in experiments/E-0176-*/report.md. Run in tmux `e0176` (Lorenzo: tutto in tmux),
  /mounts/work/lorenzo/llm-jb/plan026/run_csweep.sh smoke|full GPU[,GPU].
