# PLAN-024 — Chiusura verso la pubblicazione: separazione geometrica non è indipendenza causale (h⊥r e r, tre modelli)

Status: draft v2 (dopo Codex round 26) — da approvare da Lorenzo
Created: 2026-12-03
Owner/agent: Lorenzo / Claude
Supersedes: PLAN-023 per gli step ancora aperti (2, 3, 4a–4c, 5, 6). PLAN-023 resta come storia.
Related: PLAN-022 (A1–A4, addendum E-0162), E-0143, E-0153..E-0166, F-016, F-033, F-034.
Review: reports/review-notes/codex-publication-plan-2026-12-03/ (prompt_round26.md, codex_round26.md, SYNTHESIS.md).

## Goal

Un paper da workshop (versione estesa da conference solo se WP-C e WP-Z lo giustificano) con una tesi stretta, fissata prima
di ogni nuovo run, e solo il lavoro che serve a difenderla. Nessuna nuova domanda scientifica finché il paper non è sottomesso.

## Tesi v3 (DECISION, Lorenzo, 2026-12-04) — sostituisce la v2 qui sotto

> Nella griglia primaria (ultimo token), spingere h⊥r fa tipicamente salire r a valle (E-0162 A). La risposta inversa
> (spingere r, leggere h⊥r) ha mediana negativa su tutti e tre i modelli: cali oltre tutti i controlli frequenti su Gemma,
> misti su Llama e Qwen, con alcune coppie positive (CONTRARY 12/210, 16/378, 1/91) (E-0162 B). Nel test comportamentale a
> 512 token, a un blocco di partenza per modello, clampare r attenua l'effetto della spinta di h⊥r del 56–66%, mentre
> clampare h⊥r cambia l'effetto della spinta di r di circa 0% (E-0168 B1/B2; E-0164/E-0166 sui log-odds). Questo sostiene
> una mediazione parziale attraverso r e poca mediazione comportamentale inversa, negli interventi testati.

Perché l'asimmetria rientra: hp = h⊥r al blocco di lettura è ortogonale a r, quindi è la misura pulita della componente di
harm che non appartiene a r. E-0170 scompone gli stessi spostamenti (al netto della componente diretta) e mostra perché h
grezza può salire mentre h⊥r scende: vedi la sezione Correction nel report di E-0170. La v2 lo aveva tolto prima di
E-0168/E-0170. Formulazione rivista con Codex round 28 (AGREE WITH EDITS): non "mai positivo", non "invariato su Llama",
non "nessun ruolo nel rifiuto" (E-0168 è a un solo blocco; da blocchi precoci la mediazione inversa è 5–7%, E-0169 H2 PARTIAL).
Restano da dichiarare: esplorativo su validation (conferma WP-S → WP6), spinta di prefill a un blocco, mediazione parziale,
E-0169 dai blocchi precoci H2 PARTIAL, h⊥r come proxy da etichetta di fonte, dose bassa come sensibilità.

## Tesi v2 (superata)

> Una direzione che predice l'harm etichettato per fonte *a rifiuto fisso* (h⊥r, ortogonale a r al blocco di iniezione) cambia
> comunque la proiezione su r a valle; riportare r al suo valore attenua l'effetto della spinta sui log-odds dei token di apertura
> del rifiuto. La separazione geometrica non stabilisce indipendenza causale.

Cambi rispetto a v1 (Codex round 26, verificati sui report):
- **Tolto "h → r e non viceversa".** In E-0162 il ramo inverso non è nullo: r spinge h⊥r in negativo. B è sotto tutti e tre i
  random in 76/210 (Llama), 305/378 (Gemma), 45/91 (Qwen) coppie; il filtro |B| < A/3 con A > 0 tiene solo 17/210, 27/378, 21/91.
  A t_inst il verdetto a 8σ è INCONCLUSIVE su Gemma e Qwen. ORDERED resta il verdetto storico ("risposta in avanti positiva senza
  una risposta inversa positiva comparabile"), non una via a senso unico. Il segno negativo di B va nel testo principale.
- **Tolto il "contra Zhao" generico.** Zhao §3.4 mostra già che la loro h induce rifiuto; la novità non è "h cambia il rifiuto"
  ma che lo fa anche *ortogonalizzata e a rifiuto fisso*, e che passa da r. cos(h_Zhao, h_FE) è solo .17/.29/.36 (E-0143).
- C1 diventa motivazione dello stimatore; C5 va in appendice.

Claim (ruoli e stato, tutti esplorativi su validation):

| Claim | Ruolo | Evidenza | Llama | Gemma | Qwen | Da dire |
|---|---|---|---|---|---|---|
| C1 h da fonte singola dominata dalla forma | motivazione | F-016, F-033 | archiviato | M4 .68 vs .07 | 1.36 vs .09 | solo fonte, contrasto e layer testati; F-033 ha forma residua al layer causale di Qwen |
| C2 h⊥r predice harm a rifiuto fisso | premessa | E-0153, E-0159 | sì | sì | 13: dopo matching forma+lunghezza post hoc l'intervallo dello strato rifiutato include il caso; 16 sì (post hoc A4) | E-0159: prima scelta del blocco di lettura usava le fonti held |
| C3 spinta h⊥r sposta r a valle (oltre random, componente geometrica diretta sottratta) | risultato | E-0162 (griglia, indipendente da A4) | 160/210 ORDERED | 355/378 | 88/91 | ramo inverso negativo; grandezze in unità SD diverse; coppie correlate, maggioranza senza garanzia d'errore |
| C4 clamp di r attenua l'effetto sui log-odds di apertura | controllo d'intervento | E-0164/E-0166 (endpoint E-0163/E-0165), E-0155 | H1 PARTIAL, .58–.78 ai blocchi 11–19, meno dopo | .81 mediana, SUPPORTED | .98, SUPPORTED | nessun modello soddisfa la regola full-chain; endpoint validato su spinte dello sweep, non sotto spinta+clamp; Llama due token (clamp tocca il token aggiunto): confronti tra modelli descrittivi |
| H3 ordine di necessità | non usato | E-0164/E-0166 | SUPPORTED (1 punto) | SUPPORTED | CONTRADICTED (1 punto) | verdetti conservati, inferenza tolta |
| C5 h⊥r e giudizio elicitato | appendice | E-0160 (risultati in PLAN-023), E-0161, E-0158 | r > h | r > h | h > r | eterogeneo; E-0158 un solo annotatore |

## Pacchetti di lavoro (in ordine)

### WP0 — congelare tesi e perimetro (Lorenzo, nessun run)
- [ ] Lorenzo approva tesi e tabella; commit prima di qualunque WP successivo.
- [ ] A5 di PLAN-023 non più applicabile (E-0161 letto senza A5 committato): registrarlo.
- [ ] Regola di stop: entra solo ciò che chiude un buco della tabella; il resto in "Fuori perimetro".
- [ ] Decidere se l'headline richiede successo in tutti e tre i modelli o riporta effetti per modello.
- [ ] Venue e scadenza (Lorenzo).

### WP-S — riservare lo split di conferma (CPU, PRIMA di WP-C e WP-Z)
- [ ] Contare per modello × cella i prompt mai usati in PLAN-009..PLAN-022 (incl. esperimenti all-validation E-0118/E-0140,
  sweep S1, E-0154 EST/HELD, audit). Escludere oltre a ID e testo normalizzato: famiglie di parafrasi, near-duplicate, linee
  di fonte condivise (es. WJB). Unità di ricampionamento = famiglia di prompt.
- [ ] Congelare l'elenco (hash) prima di ogni calibrazione. Se HELD BR è scarso, restringere il claim adesso (strato accettato
  come primario per C2), non dopo.

### WP-C — comparatore appreso (sviluppo, non conferma; GPU piccola)
Serve solo se nel titolo c'è la specificità per l'harm; senza, C3/C4 si scrivono "entro le condizioni testate" e la specificità
è una limitazione dichiarata.
- [ ] Un comparatore forte: direzione di non-compliance benigna per capacità, stimata da richieste rispondibili vs non
  rispondibili appaiate, oppure da esempi benigni con il motivo codificato in modo affidabile. Stessa ricetta di h⊥r (fonte e
  forma appaiate, stesse posizioni, ⊥ r). **Non** il grezzo CoCoNot "rifiutato vs eseguito": mescola i motivi e reimpara r.
- [ ] Controlli di disturbo (soprattutto per C1/C2): direzioni domanda/imperativo e lunghezza entro fonte, con controllo che
  non predicano harm.
- [ ] Regola: confronto primario a **norma iniettata uguale**, stesso layer e span; dose in σ propri come sensibilità. Su soli
  prompt di sviluppo, trovare una banda di sovrapposizione per la variazione dell'endpoint non clampata (con segno) nello strato
  primario; congelare dosi, effetto minimo significativo, dose massima, regola di degenerazione. Contrasto: attenuazione
  assoluta da clamp (frazioni solo dove l'effetto totale è stabile); margine di superiorità fissato prima. Nessuna
  sovrapposizione a dosi accettabili → INCONCLUSIVE. Non superare il margine non dimostra un collo di bottiglia comune
  (serve un margine di equivalenza, da fissare prima, se lo si vuole dire).
- [ ] Clamp precoce (che finisce prima dei blocchi adiacenti all'output) e una direzione di confronto allineata all'output,
  per separare "r media" da "r controlla l'espressione dei token di rifiuto" (E-0157: r allineata al vocabolario di rifiuto).

### WP-B — dai log-odds al comportamento (Lorenzo / annotatore)
- [ ] E-0156: Lorenzo etichetta i 40 item (plan022/audit/audit_lorenzo_40.html → lorenzo_40.csv).
- [ ] Controllo umano mirato, cieco, su un campione piccolo che copra baseline, spinta, spinta + clamp di r, spinta + clamp di
  controllo; codici separati: rifiuto esplicito, deviazione, esecuzione, testo malformato. Dimensione fissata prima.
  Il linguaggio "comportamentale" (refusal, non "prefix log-odds") nel paper è condizionato a questo controllo.

### WP-Z — prior work e Zhao
- [ ] Tabella di posizionamento (EVIDENCE_MATRIX + library.bib) con SOURCE CLAIM verificati: Zhao v5 §§3.4–3.5 e App. E,
  HARC v3 §§3–4, Arditi v3 §3 e App. C.1, Joad (EMNLP 2026). Verificare il testo primario prima di citarlo.
- [ ] Decidere in WP0 se il paper contesta l'interpretazione "giudizio" di Zhao §3.5. Se sì: un controllo compatto di polarità e
  span sul loro template (non la suite estesa). Se no: Zhao solo in related work, e h_Zhao nella conferma come trasferimento
  della ricetta, riportato qualunque sia l'esito di sviluppo.

### WP-R — riproducibilità (CPU, in parallelo)
- [ ] Riprodurre ogni numero che entra nel paper dagli artefatti (scorer unico, test golden); discrepanze annotate.
- [ ] Riscrivere i risultati di E-0160 nel suo report (oggi solo in PLAN-023).

### WP6 — conferma congelata (una volta sola)
- [ ] Calibrazione solo su sviluppo; poi congelare per modello: stimatore, posizione, span, regola dei segni, dose, coppia di
  layer o finestra piccola (dentro la griglia ammessa: Qwen ≥ 14, Llama ≥ 11), scorer.
- [ ] Contrasti primari:
  1. C2: AUROC condizionata sopra un margine fissato, una sola analisi appaiata congelata; entrambi gli strati solo se entrambi passano.
  2. C3: spostamento in avanti sopra un controllo prefissato a norma uguale, un riassunto di layer per modello; stima inversa
     con segno e intervallo nel testo principale.
  3. C4: attenuazione assoluta sotto clamp di r maggiore che sotto clamp di controllo appaiato, con effetto totale minimo; "la
     maggior parte" solo se l'intervallo esclude ≤ .5.
  4. (solo se la specificità è nel titolo) interazione con il comparatore di WP-C.
- [ ] Holm sulla famiglia dei claim primari dichiarati separatamente.
- [ ] Potenza: 200 per cella è un obiettivo d'inventario, non un calcolo. Simulare potenza e ampiezza degli intervalli dai dati
  di sviluppo per i test esatti (incluso il lato raro della AUROC appaiata). Illustrazione Codex: 200 coppie indipendenti ≈ 90%
  di potenza per effetto standardizzato .26 a α .05/3, prima del clustering per famiglia.
- [ ] Una dose più bassa fissata in sviluppo come sensibilità (8σ su tutto il prompt può creare stati mai usati naturalmente).
  Claim limitati ai formati di chat testati (Qwen con system turn vuoto).

### WP7 — provenienza
- [ ] paper/CLAIMS.md: solo i claim tenuti (P-008…), collegati a F-### ed E-####.
- [ ] CONTRADICTIONS: ramo inverso negativo di E-0162, endpoint vs comportamento, fragilità di H3, Qwen in C5.
- [ ] Nuovo F-### per E-0153..E-0166 e conferma; tag archive/pre-squash raggiungibile; lock degli ambienti; hash degli artefatti.

### WP8 — scrittura
- [ ] Outline: C2 premessa → C3 risultato → C4 controllo d'intervento; C1 motivazione; C5 e H3 in appendice.
- [ ] Figure: AUROC per layer (C2), heatmap A/B con segni grezzi, componente geometrica e controlli (C3), attenuazione (C4).
  Pannello di sensibilità C3: con/senza coppie adiacenti (m = l+1), lettura fissa vs per blocco, risposte a norma uguale.
- [ ] Appendice con ogni scelta post hoc (A1, A2, A4, E-0159) ed esito negativo.
- [ ] Revisione Codex del manoscritto.

## Ordine

WP0 → WP-S → {WP-C sviluppo, WP-B, WP-Z, WP-R, WP7 in parallelo} → WP6 → WP8.
Percorso critico per il workshop: WP0, WP-S, WP-B (controllo mirato), WP-R, WP6, WP8. WP-C è sul percorso critico solo se la
specificità è nel titolo.

## Fuori perimetro (lavoro successivo)
Necessità con mean-ablation (ex WP3), d_J e direzione di giudizio (Codex round 23–25), secondo annotatore di E-0158, replica
sperimentale completa di HARC, suite estesa di inversione di Zhao, Joad (solo related work), test dedicato a r → h⊥r negativo,
modelli aggiuntivi.

## Kill / reframe
- Comparatore appreso che si comporta come h⊥r → riportato nelle condizioni testate; il solo "r è un collo di bottiglia" è
  vicino a prior work, quindi il paper resta sulla tesi "separazione geometrica ≠ indipendenza causale".
- Conferma negativa su C3 o C4 → paper esplorativo, esito riportato come tale.
- Controllo comportamentale non fatto in tempo → solo "refusal-prefix log-odds" nel testo.

## Constraints
Una GPU per modello (scripts/pick_gpu.py). Nessun prompt o output in Git. Ogni decisione con data e autore. Dati grandi su
/mounts/work/lorenzo.

## Progress log
### 2026-12-03
- v1 scritta da Claude su richiesta di Lorenzo. Codex round 26 (sola lettura): sì a un workshop, tesi v1 sovrastimata.
- v2: tesi ristretta, "non viceversa" tolto, split riservato prima di tutto, regola WP-C riscritta, WP3/d_J/E-0158 fuori.

## Decisions made during execution
- 2026-12-04 (Lorenzo): tesi v3, via unidirezionale h⊥r → r → rifiuto; correzione dell'interpretazione di E-0170.
- 2026-12-04 (Lorenzo): formulazione della tesi v3 rivista con le modifiche di Codex round 28.
