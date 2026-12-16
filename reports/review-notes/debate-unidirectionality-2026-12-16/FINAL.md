# Studio B: unidirezionalità della relazione h → r, separata dalla percezione del rischio

Stato: PROPOSTA concordata (Claude + Codex, 2 round, entrambi `STATUS: AGREE`, 2026-12-16). Non preregistrata e
nessun esperimento lanciato. Va riconciliata in
[PLAN-034](../../../research/plans/active/PLAN-034-reverse-test-native-readout-and-probe.md), di cui rispetta le
decisioni di Lorenzo del 2026-12-16.

## Separazione
- **Studio A (percezione del rischio):** J, h_P, X1/X2 di
  [debate-asymmetry-design FINAL.md](../debate-asymmetry-design-2026-12-16/FINAL.md).
- **Studio B (questo):** solo il trasferimento tra una coordinata di harm e una di rifiuto. Niente J, niente prompt di
  giudizio, niente selettore. Il comportamento è rimandato.

## Domanda
Se si cambia h, r cambia; se si cambia r, h cambia in misura paragonabile? La domanda va posta in un disegno in cui il
verso inverso è possibile quanto quello in avanti.

## Fattibilità (FACT esplorativo, CPU, non registrato)
Lo script è [feasibility_probe_positions.py](feasibility_probe_positions.py) e l'output è [feas.out](feas.out).
Per ogni posizione e blocco le direzioni sono stimate per differenza di medie entro strato sul train dei pool
plan011/plan010/plan021; si misura l'AUROC sul val dello stesso pool.
- All'ultimo token, h stimato lì legge l'harm a rifiuto fisso con AUROC ~.84–.95. Il valore debole di E-0197
  (.55/.72/.57) riguardava la direzione stimata a `t_inst` e letta all'ultimo token.
- Blocchi in cui tutte e quattro le AUROC sono ≥ .80: all'ultimo token Llama da ~12, Gemma da ~16, Qwen da ~16; a
  `t_inst` Llama da ~10, Gemma da ~18 (r tra i benigni al limite), Qwen da ~16.
- Limiti: val dallo stesso pool (non disgiunto per famiglia), molte righe WildJailbreak, confound "." / "?" a `t_inst`.
  Codex ha riprodotto 6 voci.

## Disegno concordato
- **Posizione:** ultimo token del prompt come primaria; `t_inst` come replica secondaria, con token finale e template
  appaiati.
- **Coordinate:** probe lineari per blocco, nativi della posizione. Rifiuto a harm fisso → r_P. Harm a rifiuto fisso,
  vincolato a essere ortogonale a r_P e normalizzato → h_P. La **stessa coppia ortonormale** serve sia per le spinte sia
  per le letture. La differenza di medie è un'analisi di sensibilità.
- **Gate:** split fit/dev/conferma disgiunti per famiglia. Soglia AUROC in ciascuno strato, ricetta del probe, coppie di
  blocchi (l, m) e relativi pesi congelati sul dev. Entrambe le coordinate devono qualificarsi in entrambi i blocchi.
  Si verifica uno spostamento incrociato nullo all'iniezione e una sensibilità della coordinata propria, a valle,
  sufficiente per il margine.
- **Intervento:** spinta solo sull'ultimo token, blocco l, lettura dello stesso token al blocco m > l, nei due versi
  sugli stessi prompt e sulle stesse coppie. Il prefisso resta fisso; l'attenzione dell'ultimo token può ripesarlo.
  La spinta su span A (tutti i token) è secondaria, perché cambia anche il contesto letto.
- **Dose e unità:** ±1 gap naturale tra celle, pesato in modo uguale tra gli strati e congelato. Anche la risposta si
  esprime in gap naturali della coordinata letta. Sensibilità a pari norma e a SD entro cella.
- **Stime:** trasferimento totale e trasferimento al netto della proiezione del percorso identità. Guadagno locale (JVP)
  con la stessa sottrazione.
- **Controlli:** direzioni random a pari norma; direzioni di disturbo fittate nella stessa posizione (lunghezza,
  punteggiatura finale).

## Verdetti (per modello; bootstrap per famiglia, appaiato sulle coppie congelate; controllo di segni e celle)
| Esito | Condizione |
|---|---|
| Solo in avanti (h → r) | Avanti oltre un minimo rilevante prefissato e oltre i controlli; IC inverso tutto dentro una banda simmetrica attorno a 0 sull'effetto al netto della geometria (conta un effetto inverso di qualunque segno) |
| Bidirezionale asimmetrico | Entrambi rilevanti e differenza di grandezza risolta |
| Bidirezionale | Entrambi rilevanti, differenza non risolta |
| Entrambi limitati | Entrambi piccoli con precisione |
| Inconclusivo | Gate falliti o IC a cavallo delle soglie |
- Il rapporto inverso/avanti resta descrittivo, per continuità con C5. Non è un gate: C5 era un rapporto tra quote di
  mediazione comportamentale.
- Il claim va qualificato se il trasferimento totale e quello al netto della geometria non concordano.
- Il claim sui tre modelli richiede che passino tutti e tre i test primari all'ultimo token.

## Distanza da Zhao
Nella reply inversion Zhao usa span diversi per le due spinte e valuta le risposte generate. Questo studio tiene fissi il
sito d'intervento, il sito di lettura e il ritardo in profondità; usa probe nativi della posizione e isola le coordinate
in modo reciproco; dà un limite quantitativo all'effetto inverso. Dentro il repo, E-0162 forniva la griglia reciproca
ed E-0190 la derivata in avanti: la novità è la combinazione.

## Da decidere (Lorenzo)
1. Spinta su un solo token come primaria, al posto dello span A della bozza di PLAN-034.
2. Regola di equivalenza al posto del rapporto < .25.
3. Valori del minimo rilevante in avanti e della banda inversa, in gap naturali.
