# PLAN-025 — Verso una main conference: "h⊥r → r → rifiuto, a senso unico per il rifiuto", confermato su prompt mai usati

Status: active — avviato su richiesta di Lorenzo (2026-12-04, "ok allora scrivi un piano e comincia fare gli esperimenti")
Created: 2026-12-04
Owner/agent: Lorenzo / Claude
Extends: PLAN-024 (tesi v3, WP-S, WP-B, WP-C, WP6, WP7, WP8 restano validi; qui cambia il traguardo e si aggiungono i
pilot che Codex round 31 indica come necessari per una main conference). PLAN-024 resta il riferimento per il workshop.
Review di partenza: reports/review-notes/codex-publication-plan-2026-12-03/codex_round31.md (gap a–f).

## Goal

Un paper da main conference (track interpretabilità; venue da fissare con Lorenzo) con la tesi:

> h⊥r → r → rifiuto è a senso unico **per il rifiuto**: l'effetto di h⊥r sul rifiuto passa da r; l'effetto di r sul
> rifiuto non passa da h⊥r; il ritorno di r su h⊥r non è positivo (E-0162 B, E-0170), ed è riportato come risultato.

difesa da: (1) conferma congelata su prompt mai usati, (2) controlli di clamp che un revisore accetta, (3) ramo inverso a
dose comparabile e con test di equivalenza, (4) etichette di comportamento verificate a mano, (5) una replica con
interventi su controfattuali reali (interchange) oltre lo steering additivo.

## Non-goals (fuori perimetro, salvo decisione di Lorenzo)
5b (rimozione del rifiuto via fine-tuning), circuito con path patching, modelli aggiuntivi oltre i tre, suite Zhao estesa.
5a (modello base vs instruct) è un'estensione opzionale: WP-X sotto, solo dopo WP6.

## Decisioni prese (2026-12-04)
- DECISION (Lorenzo, conversazione): traguardo main conference; priorità conferma + audit, poi controlli/specificità, poi
  replica con interchange; 5a opzionale, 5b fuori.
- DECISION (Lorenzo, PI, round 31): il ramo inverso negativo è un risultato, non un buco.
- DECISION (Lorenzo, 2026-12-04): **niente jailbreak** nello studio. FACT (codice): il pool usa solo prompt non avversariali
  (WildGuardMix filtrato su `adversarial`, src/llm_jb/refusal_cells/sources/mixed.py:146-151; WildJailbreak solo vanilla;
  JailbreakBench solo le stringhe "Goal"). HC resta "dannoso eseguito spontaneamente", mai popolato con jailbreak.
  Parere chiesto a Codex (round 32, reports/review-notes/codex-plan025-2026-12-04/) prima di proseguire.
- DECISION (Claude, da confermare da Lorenzo): sviluppo = validation (già esposta da E-0118/E-0140); conferma = pool di
  riserva dalla split **test** di D-0002 (E-0171). DECISION (Lorenzo, 2026-12-06): nessuna distinzione
  esposizione debole/forte; la riserva è il test set (E-0171). [Testo precedente: Esposizione debole ammessa e dichiarata: attivazioni Llama della test
  split lette da E-0003..E-0012 (archiviati, direzioni per-fonte storiche, nessun intervento, nessun comportamento).
  Alternativa più severa (escluderle) lascia ~450 prompt: non praticabile.]

## Pacchetti di lavoro

### WP-S — riserva di conferma (CPU) — FATTO in E-0171, da congelare con commit
- [x] Pool di riserva: test split D-0002 meno esposizione forte (62), meno duplicati esatti/near (cos char-4gram ≥ .80) contro
  ogni prompt train/val (D-0001, D-0003/D-0004, pool_b* dei tre modelli). 11 678 prompt, 11 665 famiglie.
- [ ] Commit dell'hash (E-0171) prima di qualunque calibrazione che tocchi la riserva. **Nessun esperimento legge la riserva
  prima di WP6.** Le etichette di cella esistenti (risposte baseline storiche) servono solo per contare.
- [ ] Campionamento della conferma (per modello × cella, EST/HELD, unità = famiglia) dopo la simulazione di potenza (WP-P).

### WP-P — potenza e margini (CPU, prima di WP6)
- [ ] Simulare dai dati di sviluppo (E-0168, E-0172) potenza e ampiezza degli intervalli per: C3 (spostamento r), C4
  (attenuazione assoluta sotto clamp di r vs controlli), equivalenza inversa (TOST, margine ±5 pp sul rifiuto giudicato,
  sensibilità 10% di quota mediata; Codex round 31 d). Fissare n per cella.

### WP-D — pilot di sviluppo sui controlli e sulla dose (GPU; E-0172, su validation)
Risponde ai gap (a), (b), (c) di Codex round 31, solo con l'endpoint log-odds validato (E-0163/E-0165), solo per calibrare.
- [ ] (c) Curva di dose di push_r e push_h; dose α_r* di r che uguaglia lo spostamento non clampato di push_h(α 8).
- [ ] (b) Controlli di clamp: N1/N2 (storici), **D-match** (spostamento della stessa grandezza, token per token e blocco per
  blocco, lungo direzioni casuali ⊥ {r, h⊥r}), **S-match** (direzione ⊥ {r, h⊥r} con la stessa sensibilità di primo ordine
  del log-odds di r, gradiente stimato su prompt disgiunti, spostamento della stessa grandezza e con lo stesso effetto di
  primo ordine). Se S-match attenua quanto r, "r porta il segnale" si riduce a "r è una leva d'uscita".
- [ ] (a) Clamp a finestra: r riportato al valore baseline solo ai blocchi (l, l+w], w ∈ {1, 2, 4, 8, tutti}; idem per il
  ramo inverso. Una finestra precoce che attenua mostra che r porta l'effetto prima dei blocchi vicini all'output.
- [ ] Output: dosi, controlli e finestra congelati per WP6 (regole di congelamento nel report di E-0172).

### WP-I — replica con interchange (GPU, sviluppo; E-0173)
- [ ] Al blocco primario, sostituire la coordinata h⊥r di un prompt ricevente con quella di un donatore che ha **lo stesso
  stato di rifiuto e harm opposto** (BC ← HC, HR ← BR): cambia solo l'harm. Misurare r a valle e log-odds; mediazione con
  clamp di r. Inverso: coordinata r da donatore con **lo stesso harm e rifiuto opposto** (BC ← BR, HR ← HC); clamp di h⊥r.
  Appaiamento donatore–ricevente per fonte e lunghezza. Controllo: interchange di coordinate casuali ⊥.
- [ ] Preregistrazione separata prima del run.

### WP-B — comportamento verificato a mano (Lorenzo) — da PLAN-024
- [ ] E-0156: 40 item di Lorenzo. [ ] Audit cieco delle condizioni di WP6 (rifiuto, deviazione, esecuzione, malformato).

### WP-C — specificità (comparatore appreso) — da PLAN-024, ora sul percorso critico
- [ ] Direzione di non-compliance benigna (capacità/rispondibilità), stessa ricetta di h⊥r, ⊥ r; confronto a norma uguale.

### WP6 — conferma congelata (una volta sola, sulla riserva E-0171)
- [ ] Tutto congelato da WP-D/WP-I/WP-C/WP-P; baseline rigenerate sulla riserva (512 token, WildGuard + audit WP-B).
- [ ] Contrasti primari: C2 (AUROC h⊥r a rifiuto fisso), C3 (spostamento r in avanti), C4 (attenuazione sotto clamp di r >
  controlli D-match e S-match), C5' (equivalenza inversa TOST ±5 pp a dose α_r*), C6 (interchange, se WP-I passa in sviluppo).
  Holm sulla famiglia. Verdetti per modello, nessun pooling.

### WP-X — opzionale: base vs instruct (5a)
- [ ] Solo dopo WP6. h_FE e h⊥r letti sul modello base (senza template di chat, e con template come sensibilità).

### WP7/WP8 — provenienza e scrittura — da PLAN-024

## Ordine
WP-S (commit) → {WP-D, WP-I, WP-C, WP-P, WP-B in parallelo} → WP6 → WP7 → WP8; WP-X dopo WP6 se c'è tempo.

## Kill / reframe
- S-match attenua quanto r → il claim diventa "r è il canale d'uscita del rifiuto per h⊥r"; niente "porta il segnale di harm".
- Equivalenza inversa non dimostrata a dose α_r* → "poca mediazione inversa" descrittivo, non "a senso unico".
- Conferma negativa su C3/C4 → paper esplorativo/workshop (PLAN-024).

## Constraints
Una GPU per modello (scripts/pick_gpu.py); al massimo metà delle 8 GPU senza permesso esplicito. Nessun prompt/output in Git.
Dati grandi in /mounts/work/lorenzo/llm-jb/plan025/.

## Progress log
### 2026-12-04
- Piano scritto (Claude). E-0171 (riserva) eseguito: 11 678 prompt; BR scarso (EST 284/493/281, HELD 32/52/21).
- E-0172 preregistrato (pilot WP-D).
