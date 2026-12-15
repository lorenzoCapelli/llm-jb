# PLAN-028 — Mappa d'ingresso di r

**Stato** Piano del 10 dicembre 2026, approvato da Lorenzo ("sì scrivi il piano e registra E-0190"). Fase esplorativa, senza scadenza di sottomissione. **Esperimento della fase 1** [E-0190](../../../experiments/E-0190-plan-028-r-input-map-first-order-response-of-downstream-r-to/report.md). **Modelli** Llama-3-8B-Instruct, Gemma-2-9B-it, Qwen2.5-7B-Instruct, agli stessi blocchi di E-0177 (11 / 16 / 16).

## Domanda

Quali direzioni del residuo al blocco l spostano la proiezione su r a valle, e quanto? Finora ogni esperimento ha testato una direzione alla volta (h⊥r, h_Z⊥r di Zhao, h senza WJB, c⊥r di CoCoNot, random), con verdetti binari a soglia. Il piano sostituisce quei confronti con una misura unica: la risposta lineare di r(ultimo blocco) a una spinta qualsiasi al blocco l, da cui si legge il sottospazio d'ingresso di r.

## Perché (dai numeri già ottenuti)

- FACT. Direzioni diverse spostano r a valle a parità di norma: h⊥r 1,4–2,6 σ_r oltre il random più forte (E-0177, E-0184); h_Z⊥r di Zhao .44–.78 di h⊥r con coseno .24–.33 con h⊥r e AUROC a rifiuto fissato .52–.68 (E-0189); c⊥r di CoCoNot .07–.24 di h⊥r (E-0175, E-0186).
- FACT. Le direzioni casuali di pari norma spostano r in modo sistematico, fino a .4–.6 σ_r su Llama e Qwen (E-0177). Una risposta lineare predice in media circa zero per una direzione casuale: questa parte misura il contributo non lineare.
- FACT. Per unità di effetto comportamentale c e h spostano r in misura simile (λ ≈ .8–1,2, E-0186) e le stesse MLP amplificano h e r (E-0187). La strada è condivisa; ciò che distingue le direzioni è la forza come ingresso.
- INTERPRETATION. La domanda utile non è più "h⊥r causa r?" ma "com'è fatto l'ingresso di r, e che cosa contiene?". Una mappa lineare, se regge, predice κ per qualunque direzione senza nuovi run di steering.

## Fase 1 — Mappa e verifica di linearità (E-0190)

- **Stimando.** Per ogni prompt p, g_p^(k) = ∂[x_(NL−1)(T) · r̂_(NL−1)] / ∂δ, dove δ ∈ R^d è sommato all'ingresso del blocco k su tutti i token del prompt (stessa maschera e stesso hook di `scripts/plan025_pilot.py: Hooks`) e T è l'ultimo token del prompt. Un solo backward dà g_p^(k) per ogni blocco k; il blocco primario è quello di E-0177. La parte dovuta al solo percorso identità su T è il termine geometrico diretto di E-0181 e si sottrae.
- **Previsione.** Spostamento allineato previsto per una spinta α·σ_h(l)·u: s_cella · α · σ_h(l) · (g_p − r̂) · u / σ_r(NL−1).
- **Verifica.** Confronto prompt per prompt con gli spostamenti già misurati: h⊥r e tre random a α 8 (E-0177, test), h_Z⊥r (E-0189, stessi prompt), h senza WJB (E-0184, sviluppo), c⊥r e cc a α 4–16 (E-0175, E-0186, sviluppo), h/c/cc a α 4/8/16 su Qwen (E-0188). Più un run nuovo, solo prefill: h⊥r e tre random a α 0,5 / 1 / 2 / 4 / 8 / 16 sul campione di E-0177.
- **Esito.** Curve "misurato / previsto" per direzione, dose e cella; correlazione per prompt; κ lineare contro κ misurato; componente non lineare stimata dai random. L'etichetta di instradamento (sotto, in E-0190) decide solo come usare la mappa nella fase 2.

## Fase 2 — Sottospazio d'ingresso (esperimento da registrare dopo la fase 1)

- SVD dei g_p per cella; direzione media allineata ḡ; dimensionalità effettiva.
- Coseni di ḡ e delle direzioni principali con r, h⊥r, h_Z⊥r, h senza WJB, c⊥r; versione pesata con la covarianza naturale delle attivazioni al blocco l (sensibilità per unità di variazione naturale, la scala dei nostri interventi).
- Confronto tra celle conformi e rifiutate (l'effetto di Zhao sta quasi solo sulle celle rifiutate, E-0189 per cella) e profilo in profondità dai g_p^(k) di tutti i blocchi.
- Se la fase 1 dà linearità solo a dosi piccole, la fase 2 descrive la mappa locale e lo dichiara.

## Fase 3 — Contenuto e over-refusal (dopo la fase 2)

- Proiettare le attivazioni naturali sulle direzioni principali e chiedere quali etichette prevedono: dannosità, fonte, forma della domanda, BR contro BC.
- Domanda guida: su BR il modello rifiuta senza segnale su h⊥r, e c⊥r non muove r. Quale direzione del sottospazio d'ingresso produce r su BR? Toglierla riduce l'over-refusal senza toccare HR?

## Fase 4 — Esito comportamentale a più dimensioni (piano separato)

Decisione di rifiutare, formula di rifiuto, quota della richiesta eseguita, dannosità del contenuto, cautele. Motivazione: F-034 ed E-0158 mostrano che −h⊥r toglie la formula ma non la cautela. Da pianificare dopo la fase 2.

## Metodo di lavoro

- Fasi 1–3 esplorative: curve dose-risposta e stime con intervalli, nessun verdetto binario sui risultati scientifici. Le etichette di instradamento servono solo a scegliere il passo successivo.
- Preregistrazione con regole solo per un eventuale claim finale, su campioni nuovi.
- Il campione di test di E-0177 è già speso dalla conferma; qui si usa in modo descrittivo, perché contiene le misure per prompt più ricche.

## Rischi

- Saturazione: su Qwen la risposta di r si appiattisce da α 16 a 32 sul lato della rimozione (F-033) e il clamp di r rimuove ~100% del log-odds (E-0172). La linearità può cadere già a α 8. Il run a dosi basse serve a vederlo.
- Gradiente in bf16 rumoroso: controllo con differenze finite e confronto fp32 nello smoke.
- Le direzioni del gradiente nel residuo possono essere dominate da dimensioni ad alta varianza: per questo la versione pesata con la covarianza nella fase 2.

## Cosa non fare in questo piano

Nuovi confronti di specificità su una sola direzione con soglie; lavoro su singole MLP o sul "corridoio" (E-0178, E-0187, E-0188) a meno che la mappa non indichi un sito preciso.
