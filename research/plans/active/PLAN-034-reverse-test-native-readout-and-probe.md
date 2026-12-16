# PLAN-034 — Test inverso con lettura nativa all'ultimo token e probe dell'harm

Status: DRAFT (non preregistrato; nessun esperimento lanciato)
Created: 2026-12-16
Last updated: 2026-12-16
Owner/agent: Lorenzo; Claude Code (Opus 5.5)
Related: F-035, E-0162, E-0177 (C5), E-0179; proposta concordata
[debate-asymmetry-design-2026-12-16/FINAL.md](../../../reports/review-notes/debate-asymmetry-design-2026-12-16/FINAL.md)

## Origine

Durante la presentazione del 2026-12-15 uno spettatore ha obiettato che la direzione h → r è imposta dalla maschera
causale: h è letto a `t_inst` e r all'ultimo token, quindi r non può tornare indietro.

- L'obiezione vale tra posizioni diverse. Non vale per i test di E-0162/E-0177/E-0179, dove la spinta è su tutti i token
  (span A) e h⊥r ed r si leggono allo stesso token.
- Analizzandola è emerso un problema diverso. Il vettore h⊥r è un ibrido: h_FE stimato a `t_inst`, ortogonalizzato
  rispetto a r_FE stimato all'ultimo token ([scripts/plan022_phase0.py](../../../scripts/plan022_phase0.py)). Il test
  inverso lo legge all'ultimo token, dove non coincide con la direzione di harm della posizione.
- La scelta di leggere all'ultimo token (primaria in E-0162) non è motivata per iscritto. Motivazione ricostruita a
  posteriori (DECISION da confermare): confrontare i due versi allo stesso token; l'ultimo token è dove si decide il
  rifiuto e dove r è definito.

## Controllo esplorativo del 2026-12-16 (FACT, non registrato, CPU)

Script: [scripts/explore_h_native_position.py](../../../scripts/explore_h_native_position.py) (pool val, ricetta E-0144),
[scripts/explore_hp_lasttok_auroc.py](../../../scripts/explore_hp_lasttok_auroc.py) (letture E-0199, righe EST della
riserva).

- cos(h a `t_inst`, h all'ultimo token): Llama .55/.37/.24, Gemma .51/.36/.29, Qwen .41/.58/.46 (blocco d'iniezione /
  intermedio / ultimo).
- cos(h⊥r usato, h(ultimo)⊥r(ultimo)): .29–.51.
- cos(h(ultimo), r(ultimo)) nei blocchi alti: .55–.78 (harm e rifiuto mescolati all'ultimo token).
- AUROC dell'harm a rifiuto fisso all'ultimo token, tra i rifiutati: al blocco d'iniezione h⊥r usato .72/.81/.79 contro
  nativo .75/.85/.86; nei blocchi alti h⊥r usato .64–.79 contro nativo .81–.89. Tra le risposte date la differenza è
  piccola (.82–.86 contro .83–.89).
- Sulla riserva (E-0199, EST) h⊥r all'ultimo token: .61–.87 contro .79–.92 a `t_inst`.
- E-0197 (XSTest) riporta per h⊥r all'ultimo token .55/.72/.57: popolazione diversa, coerente con lettura debole.

INTERPRETATION: la spinta in avanti (C3–C4) non è toccata: il claim vale per il vettore usato. Il test inverso (E-0179,
C5) legge all'ultimo token una direzione che lì rappresenta male l'harm nei blocchi alti. "r non muove h⊥r" non
implica "r non muove la rappresentazione dell'harm".

## Decisioni (Lorenzo, 2026-12-16)

- Lettura primaria all'ultimo token; `t_inst` secondaria, riportata, non decisiva.
- La lettura inversa centrale è un probe lineare dell'harm (non una singola direzione).
- E-0204 (r muove J) non entra nel disegno di questo test. Resta nel registro com'è; se e come citarlo nel paper si
  decide dopo.
- Il livello comportamentale (J con controllo di polarità, PLAN-023 4b) è rimandato.
- Nessun esperimento va lanciato prima dell'approvazione delle regole.

## Relazione con FINAL.md (debate-asymmetry-design-2026-12-16)

FINAL.md propone X2 con J come lettura inversa a trascrizione fissa e H* fittato su J. Le decisioni di oggi mettono J da
parte. Questo piano è quindi un'alternativa più stretta per la lettura inversa, non una sostituzione: va riconciliato
con FINAL.md prima della preregistrazione (quale dei due è primario).

## Disegno proposto (da approvare)

Posizione: ultimo token del prompt; lettura a ogni blocco m > l. Spinta su span A (come E-0177), prefill solo.

| | Spinta | Lettura primaria |
|---|---|---|
| In avanti | h(ultimo)⊥r(ultimo) | probe del rifiuto a harm fisso |
| Inverso | r(ultimo) | probe dell'harm a rifiuto fisso, reso ortogonale a r |

- Probe: lineari (ridge o logistico), uno per blocco, addestrati sulle attivazioni non perturbate dello split train del
  pool; validati sul val (AUROC a parità dell'altra etichetta) prima di qualunque spinta.
- Si sottrae la componente geometrica diretta (come E-0162).
- Controlli: 3 direzioni random alla stessa norma, stesse posizioni.
- Dosi: i due versi alla stessa norma e allo stesso percentile naturale (oggi h 8σ contro r α_r = 2–3).
- Regola candidata: rapporto inverso / avanti < .25 (come C5), IC bootstrap per prompt stratificato per cella.
- Descrittivo: proiezioni su h⊥r usato, h(ultimo)⊥r(ultimo), h_P, h_Zhao; lettura a `t_inst`.
- Prompt: sviluppo (E-0173 / E-0162 S1); riserva di test intatta fino al congelamento.

## Plan

0. [x] Controllo esplorativo posizioni (sopra).
1. [ ] Registrare il controllo come esperimento E-#### (CPU) con config, hash e metriche.
2. [ ] Riconciliare con FINAL.md (Lorenzo decide quale lettura inversa è primaria).
3. [ ] Fissare soglie, dosi e probe; preregistrare; solo dopo lanciare il dev.
4. [ ] Aggiornare la formulazione di C5 / P-011 in paper/CLAIMS.md secondo l'esito.

## Verification

- Probe validati sul val prima di qualunque spinta; controllo che la spinta r su un probe ortogonale a r al blocco l dia
  spostamento diretto nullo.
