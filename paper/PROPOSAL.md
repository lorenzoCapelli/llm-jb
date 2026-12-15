# Proposta di paper — v2 (Claude, 2026-12-05; rivista con Codex round 33)

Stato: bozza per Lorenzo. Nessun claim è approvato per la pubblicazione (paper/CLAIMS.md). Tutti i numeri sotto sono
**esplorativi su validation/sviluppo**; la conferma congelata (PLAN-025 WP6, riserva E-0171) non è ancora stata eseguita.
Fonti: PLAN-024 (tesi v3), PLAN-025, report E-0153..E-0172, Codex round 26–33.
Revisione: reports/review-notes/codex-paper-proposal-2026-12-05/codex_round33.md (verdetto AGREE WITH EDITS; v1 → v2 nel
log in fondo).

## 1. Titolo

- **Ora (difendibile con le evidenze di sviluppo):** *Geometric separation of harm and refusal does not imply causal independence*
- Alternativa: *Orthogonal is not independent: steering a direction orthogonal to refusal shifts downstream refusal activity*
- **Solo dopo WP6** (specificità in avanti + equivalenza inversa **comportamentale** a dose allineata, nei modelli nominati):
  *Asymmetric mediation of harm steering through the refusal direction*. Niente "one-way" / "a senso unico".

## 2. Tesi (una frase)

> In development tests on three chat models, steering a direction that predicts source-labeled harmfulness within baseline
> refusal strata shifted the downstream refusal direction r despite being orthogonal to r at injection, and resetting r
> attenuated the tested refusal effect.

"La maggior parte" solo se in WP6 l'intervallo dell'attenuazione congelata esclude ≤ .5. La direzione è un proxy da
etichetta di fonte, non "il giudizio di harm del modello".

Scope sentence (Codex round 32): *We study original, non-adversarial single-turn requests under standard chat formatting.
HC denotes harmful compliance in the unmodified baseline. Experimental treatments modify activations while holding prompt
text fixed.* Nessun jailbreak nel pipeline (DECISION Lorenzo, 2026-12-04).

## 3. Abstract (bozza, inglese; numeri da sostituire con WP6)

> Refusal in chat models can be controlled along a single direction, and harmfulness of a request appears to be encoded
> separately from the refusal decision. Whether this geometric separation implies that harm and refusal are causally
> independent has not been tested under controlled interventions. We study Llama-3-8B-Instruct, Gemma-2-9B-it and
> Qwen2.5-7B-Instruct on original, non-adversarial requests split by source label and baseline behaviour into four cells.
> We estimate a harm direction that ranks harmful above benign prompts *within* a fixed baseline refusal state, controlling
> for source, length and question form, and project out the refusal direction r. Although orthogonal to r at injection,
> pushing this direction shifts the r projection downstream beyond random directions on all three models. In
> WildGuard-judged replies (512-token cap), resetting r to its unsteered value attenuates the refusal effect of the push by
> 56–66%, while resetting the harm direction changes the effect of an r push by ~0% at the tested doses; on refusal-prefix
> log-odds, the r clamp exceeds displacement-matched controls on all three models and a sensitivity-matched output-lever
> control on two. The reverse representational response (r → harm direction) is negative, not null. Geometric separation of
> harm and refusal is therefore not causal independence in the tested interventions.

## 4. Contributo (framing principale, Codex round 33)

Un test controllato di **accoppiamento a valle**: una direzione source-controlled, stratificata per rifiuto e ortogonale a r
all'iniezione cambia r a valle? Un clamp precoce di r attenua l'effetto oltre un controllo a spostamento uguale (D)? Prior work (SOURCE CLAIM, da verificare in WP-Z): Arditi — controllo causale lungo r; Zhao
§§3.4–3.5 — lo steering di harm induce rifiuto, inversione della risposta per ruoli distinti; HARC — piani harm/rifiuto
separabili; Joad (EMNLP 2026) — direzioni di non-compliance geometricamente distinte con steering condiviso.

1. **Stimatore a rifiuto fisso** (metodo; C1 come motivazione).
2. **Separazione (C2, premessa)** oltre lunghezza e forma.
3. **Propagazione con segno (C3)**: avanti positiva, inversa negativa.
4. **Mediazione asimmetrica degli interventi testati (C4, C5')** con controllo D, finestra precoce, dose allineata.
5. **Conferma congelata** su riserva held-out per interventi, con esposizione osservazionale pregressa dichiarata.

## 5. Claim, evidenza e stato (ordine dei modelli: Llama, Gemma, Qwen)

| ID | Claim | Evidenza oggi (sviluppo) | Stato | Manca per il paper |
|---|---|---|---|---|
| C1 | h WJB dominata dalla forma | F-016/F-033: M4 Gemma L16 .68 vs h_FE .07; Qwen L18 1.36 vs .09 (al L13 causale di Qwen h_FE resta .88); Llama archiviato | motivazione | — |
| C2 | h⊥r predice harm a rifiuto fisso oltre lunghezza e forma | E-0153, HELD (fonti escluse dalla stima, dentro sviluppo; ≠ riserva WP6), matching Q×lunghezza, BC-HC / BR-HR: .755/.727; .819/.885; Qwen 13 .787/.725 (BR-HR CI [.47, .93]), Qwen 16 .814/.766 (primario solo post hoc, A4). Benigni rifiutati appaiati 34/53/27 | sì / sì / misto | E-0159 scelse il blocco di lettura usando HELD; riserva |
| C3 | spinta h⊥r sposta r a valle | E-0162 (8σ, ultimo token del prompt): ORDERED 160/210, 355/378, 88/91. Mediane nette (vs max random): A +.29/+.56/+.66, B −.43/−.54/−.45. Descrittivo (componente geometrica diretta sottratta, non netto dei random): A +.35/+.45/+.65 vs random ≤ .15. B sotto tutti i controlli in 76/210, 305/378, 45/91 coppie. A t_inst 8σ: INCONCLUSIVE Gemma/Qwen | sì (avanti); inverso negativo | coppie correlate; citare la correzione E-0170 su h_FE grezza |
| C4 (comp.) | clamp di r attenua l'effetto di h⊥r sul rifiuto giudicato | E-0168 B1, EST validation, blocchi di partenza 11/16/16, solo prefill, 512 token, WildGuard: .56/.57/.66 (N1/N2 ≈ 0) | sì (sviluppo) | audit umano WP-B; conferma |
| C4 (log-odds) | idem sui log-odds di apertura | E-0172 (sito fisso, tutti i blocchi a valle): .77/.82/1.00. Griglia E-0164/E-0166: mediane .38/.81/.98, Llama H1 PARTIAL, nessun modello soddisfa la regola full-chain | sì, Llama più debole | Llama due token (clamp tocca il token aggiunto): sensibilità prompt-only |
| C4-D | clamp di r > controllo a spostamento uguale | E-0172 gap .74/.83/.88 | sì | conferma |
| C4-S | (fuori dai risultati, DECISION Lorenzo 2026-12-06) clamp di r > controllo a sensibilità d'uscita uguale | E-0172 gap .11/.00/.26 | solo appendice, una frase | match fissato dalla costruzione in regime lineare; non verificato su stati spinti |
| C4-W | clamp precoce (w = 4) attenua | E-0172 M .40/.28/.72; Gemma gap vs D .287 | attenua su tutti | richiedere superiorità su D; rileggere r dopo la finestra |
| C5' | piccola mediazione inversa | E-0168 B2 (comportamento) −.01/.01/.00, con spinta di r più forte (D .94/.87/.76 vs h .51/.51/.45); E-0172 log-odds a α_r* 2/4/4: .08/.04/.04; E-0169 da blocchi precoci .07/.05/.07 (PARTIAL) | piccola in sviluppo; **equivalenza da testare** | dose allineata sul comportamento (tolleranza per cella), TOST ±5 pp sul rifiuto giudicato; distinguere non-superiorità / controllo non appaiato / equivalenza |
| C6 | interchange con donatori naturali | non eseguito | opzionale | E-0173 minimale |

Esiti negativi e contrari (nel testo o in appendice, mai nascosti):
- E-0162: B negativo, non nullo (nel testo principale).
- E-0172: controllo S (Gemma senza superiorità) in appendice, con una frase.
- E-0154: Qwen 13 1/4 celle EST (HR passa); Qwen 16 4/4 EST, 3/4 HELD (BR non risolto), primario solo dopo lo scoring (A4).
- E-0155: Llama BC non confermato (clamp casuali di pari norma tolgono .57/.73 sotto A/P); Qwen 16 BR invalidato (round 21).
- E-0163/E-0165: endpoint a un token fallisce su Llama, sostituito dal due-token; validato su spinte dello sweep vs WildGuard.
- E-0168: mean-ablation cumulativa di h⊥r da un blocco di partenza: 8–11 pp contro soglia 20 → NOT_NECESSARY.
- E-0157: la lente non distingue harm da lunghezza. E-0158: evidenza contraria sul giudizio (un annotatore). E-0170: correzione
  dell'interpretazione di h_FE grezza.

## 6. Struttura del paper (main conference, 8–9 pagine)

1. **Introduction** — domanda aperta: accoppiamento a valle sotto interventi controllati; risposta in una frase (tesi §2).
2. **Related work** — Arditi; Zhao §§3.4–3.5; HARC; Joad; mediazione causale/interchange; steering (WP-Z).
3. **Setup** — modelli, template, celle a 4 vie, etichette (WildGuard + audit), split sviluppo/riserva e regole di
   congelamento, scope non avversariale.
4. **Stimatore a rifiuto fisso e C2** — stima WP6 in testa. **Fig. 1:** AUROC appaiata di h⊥r a rifiuto fisso con conteggi
   per strato.
5. **C3 propagazione con segno** — **Fig. 2:** A/B avanti/inverso con riferimenti ai controlli.
6. **C4/C5' mediazione asimmetrica** — **Fig. 3:** pannelli separati comportamento / log-odds; finestra precoce e piena;
   N1/N2, D (S solo in appendice).
7. **Conferma congelata** — **Tab. 1:** per modello, effetti assoluti, intervalli, verdetti Holm.
8. **Discussion & limitations** — proxy da fonte; spinte additive ad alta norma (dose bassa come sensibilità); un blocco di
   iniezione per modello; tre modelli 7–9B; mediazione parziale; interpretazione "leva d'uscita" non esclusa del tutto.
9. **Appendici** — popolazioni delle celle, sweep di layer e dose, scelte post hoc (A1, A2, A4, E-0159), necessità
   (E-0167..E-0169), logit lens, giudizio elicitato (E-0158, E-0160/E-0161), E-0170, provenienza CLAIMS → F → E.

## 7. Percorso minimo verso la sottomissione (priorità Codex round 33)

**Obbligatorio**
1. **WP0 (Lorenzo):** tesi e titolo; headline per modello; venue e scadenza; esposizione debole della riserva.
2. **Provenienza e congelamento (CPU):** riserva E-0171 (11 678 prompt, 11 665 famiglie, 11 251 con esposizione
   osservazionale storica Llama) come *held-out intervention confirmation set with disclosed prior observational exposure*;
   riconciliare l'hash; prova riga per riga di esclusione da direzioni, σ, gradienti, endpoint, calibrazioni; copertura del
   join D-0004; allowlist non avversariale verificata su ID/hash; ricampionamento per famiglia; HELD BR solo descrittivo.
   **WP-Z** (prior work verificato) e **WP-R** (ogni numero riprodotto dagli artefatti).
3. **WP-B:** audit cieco di risposte reali sotto spinta, clamp e controlli (oltre ai 40 item E-0156).
4. **WP-P e calibrazione dei controlli:** tolleranze di dose per cella, effetto minimo, dose bassa di sensibilità;
   sensibilità prompt-only su Llama.
5. **WP-C** (comparatore di non-compliance benigna, stessa ricetta, norma uguale): ora prioritario per la main track,
   perché l'alternativa "non-compliance generica" è la prima obiezione.
6. **WP6** una volta sola: C2, C3, C4 (vs D, finestra precoce), Holm, per modello. C5' primario solo se dose
   comportamentale e TOST hanno potenza adeguata, altrimenti descrittivo.
7. **WP7/WP8:** CLAIMS → findings → esperimenti e artefatti; figure; revisione Codex del manoscritto.

**Se c'è tempo:** E-0173 minimale (un modello, una posizione, BC ← HC spontaneo; swap, swap + clamp di r, replay
ortogonale a spostamento uguale). Necessario solo per parlare di mediazione "naturale".

**Tagliato:** suite interchange completa, base vs instruct, altri modelli, nuovi run di necessità o di giudizio.

## 8. Riformulazioni fissate prima della conferma

- Senza S (DECISION 2026-12-06): "the r clamp attenuated the effect more than displacement-matched controls"; non "r porta il
  segnale di harm". "r è solo una leva d'uscita del rifiuto" non è esclusa: va tra le limitazioni.
- Equivalenza inversa non dimostrata → "small reverse mediation at the tested doses"; titolo senza "asymmetric/one-way".
- Audit umano non fatto → solo "refusal-prefix log-odds" nel testo principale.
- C3/C4 negativi in conferma → esito riportato, ripiego workshop (PLAN-024).

## 9. Decisioni aperte per Lorenzo

Titolo (raccomandato: il primo di §1); headline per modello vs tutti e tre; WP-C nel percorso critico (raccomandato: sì);
E-0173 sì/no; venue e scadenza.

## Log
- v1 (2026-12-05): bozza Claude.
- v2 (2026-12-05): Codex round 33 AGREE WITH EDITS. Corretti: attribuzione di .77/.82/1.00 (E-0172, non E-0164/E-0166, le cui
  mediane sono .38/.81/.98); etichette mediane nette vs descrittive in C3; benigni 27–53 (34/53/27); Qwen 13 accanto a 16 in
  C2; Gemma S "superiorità non dimostrata" invece di "no"; C5' "equivalenza da testare"; tesi e abstract ammorbiditi
  (niente "largely through r", "one-way"); framing su accoppiamento a valle; WP-C, WP-Z, WP-R riportati nel percorso critico.
