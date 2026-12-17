# Long paper dal filone ultimo token — esito del dibattito Claude/Codex (2026-12-17, round 3-4)

Testi: r3_claude.md, r3_codex.md, r4_claude.md, r4_codex.md. STATUS: AGREE. Nulla è stato lanciato.
Fonte nuova: RefusalTrace, letto per intero ([nota](../../../research_notes/sources/refusaltrace-iclr2027.md)).

## Titolo (INTERPRETATION condivisa)
*All'ultimo token del prompt, intervenire su una coordinata predittiva di harm e su una coordinata di rifiuto le fa
muovere a vicenda. Con gli interventi specificati, riportare r al suo valore a valle attenua l'effetto della spinta
di harm sul rifiuto generato molto più di quanto il reset reciproco attenui l'effetto della spinta di r.* L'abstract
dice su quanti modelli regge il risultato completo.

## Cosa resta nostro rispetto alla letteratura
- RefusalTrace ha il percorso in avanti a tre stadi con controlli appaiati all'ultimo token. Non ha il test inverso,
  stima la direzione di harm confondendola con il rifiuto (probe "harmful rifiutato vs benigno accettato") e lavora
  su 100 coppie senza conferma held-out.
- Nostro: stima a rifiuto fissato; interventi reciproci sulle stesse due coordinate, stesso token, stessi blocchi;
  trasferimento inverso misurato (E-0213) e uso inverso limitato (B2'); conferma preregistrata su 3 modelli.

## Esperimenti (ordine; GPU-h A6000)
| # | Esperimento | Stato | GPU-h |
|---|---|---|---:|
| 0 | Pilota di arresto su Llama: spinta/reset solo all'ultimo token, ~100 prompt, TAIL come controllo positivo | necessario | 0.3-0.5 |
| 1 | X1 + X3 ridotto: entrambe le spinte e i reset reciproci solo all'ultimo token; dosi con segno in prefill; generazione a 2 dosi non saturate; controllo della maschera su un token precedente | necessario | 4-6 |
| 2 | X4: comparatore CoCoNot all'ultimo token, calibrato su un effetto comportamentale pari a hL | necessario | 1-2 |
| 3 | X5a: sensibilità a valle (derivata di log-odds del rifiuto e di r tardivo rispetto a hL e a r, per blocco) × trasferimento; verifica con piccole spinte al blocco m | necessario | ~0.3 |
| 4 | X5b: ripristino di gruppi attention/MLP in una finestra breve, con reinserimento della sola componente r; due modelli; niente atlante delle teste | necessario | 2-4 |
| 5 | X6: coppie WildJailbreak vanilla/riscrittura (raggruppate per richiesta, famiglie esposte escluse): guadagno hL->r e attenuazione, con leggibilità preservata | necessario per il long, dopo X1 | 1.5-2.5 |
| 6 | X8 + X9: conferma congelata sulle famiglie E-0171 non esposte; margine inverso per modello; audit umano cieco | necessario | 3-5 |
| - | X7: quarto modello (Mistral), da fissare prima di X8 | opzionale | 2-3 |
| - | Replica nativa a t_inst; atlante delle teste | tagliati | - |
Totale circa 12-20 GPU-h, più l'annotazione umana.

## Regola dopo il pilota
- Go: TAIL si replica, entrambe le spinte all'ultimo token hanno leva sul comportamento, il reset in avanti attenua
  oltre il suo controllo e non ci sono segni di attenuazione inversa paragonabile.
- No-go per il titolo "stesso token": TAIL si replica ma l'effetto di harm all'ultimo token è stretto sotto una soglia
  significativa fissata prima.
- Revisione prima della conferma: attenuazione inversa paragonabile, oppure trasferimento inverso escluso in modo
  stretto. Intervalli larghi o TAIL fallito: inconclusivo.

## Wording per modello
Un modello conta per il titolo solo con trasferimento inverso misurabile, attenuazione in avanti e attenuazione
inversa entro il margine. Con 3 modelli "in each model", con 2 "in two of three". Gemma (B2' PARTIAL) e la dipendenza
di Qwen da dose e fonte vanno riportate.

## Scheletro (8 pagine ARR)
Intro+RW 1.5; §3 stima e leggibilità per fonte (E-0214) 1; §4 comportamento e localizzazione (E-0210, E-0212, X1) 1;
§5 trasferimento reciproco, attenuazione, specificità (E-0213, E-0211, X1, X4) 1.5; §6 sensibilità a valle e
componenti (X5a/b) 1; §7 coppie jailbreak (X6) 0.75; §8 conferma + audit (X8, X9) 1; conclusione 0.25. Ibrido
vecchio in appendice; Limitations a parte.
