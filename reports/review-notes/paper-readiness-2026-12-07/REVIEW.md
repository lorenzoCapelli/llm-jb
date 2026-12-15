# Il paper è pronto da scrivere

## Valutazione

**E-0177 sostiene un paper empirico sull’accoppiamento a valle fra una direzione associata alle etichette di dannosità e la direzione di rifiuto.** La conferma preregistrata su Llama, Gemma e Qwen rende la tesi più solida della versione esplorativa del 5 dicembre. Una submission ARR per ACL 2027 è un obiettivo ragionevole se si chiudono audit e provenienza. La main track è ambiziosa dato il margine di novità rispetto ai lavori più vicini e l'incertezza sulla specificità. Findings è un esito plausibile dello stesso percorso di revisione. [E-0177](../../../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/report.md) · [Call ACL 2027](https://2027.aclweb.org/calls/main/)

## Risultato da mettere al centro

L’intervento lungo la direzione associata alle etichette di dannosità, ortogonale alla direzione di rifiuto al punto d’iniezione, sposta il segnale di rifiuto nei blocchi successivi oltre i controlli casuali. Ripristinare la proiezione di rifiuto attenua l’effetto comportamentale misurato da WildGuard oltre i controlli a parità di spostamento. L'attenuazione relativa inversa resta al di sotto del margine preregistrato in tutti e tre i modelli, alle dosi testate. [P-009–P-011](../../../paper/CLAIMS.md) · [Metriche originali e verifica](../../../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/verification.json)

| Modello | Shift a valle oltre il maggiore controllo, in σ di r | Attenuazione diretta oltre i controlli, punti percentuali | Rapporto tra quota inversa e diretta |
|---|---:|---:|---:|
| Llama-3-8B-Instruct | 1,41 [1,33; 1,49] | 28,9 [24,3; 33,7] | 0,054 [0,008; 0,107] |
| Gemma-2-9B-it | 1,80 [1,68; 1,91] | 24,5 [20,4; 28,8] | 0,003 [−0,065; 0,068] |
| Qwen2.5-7B-Instruct | 2,03 [1,92; 2,14] | 34,8 [30,3; 39,2] | 0,114 [0,040; 0,188] |

Intervalli bootstrap al 95%. Tutti i contrasti superano la correzione di Holm per modello. Gli intervalli sulla quota diretta attraversano il 50% su Llama e Gemma. Il risultato inverso è una piccola quota relativa, con stime puntuali positive e incertezza fra modelli. [F-035](../../../research/FINDINGS.md) · [E-0177](../../../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/report.md)

## Obiezioni da affrontare

1. **Interpretazione causale e novità.** Zhao et al. mostrano già che un intervento lungo una direzione associata alla dannosità induce rifiuto. Joad et al. riportano controllo comportamentale condiviso da direzioni distinte. Weng et al. testano il ripristino a valle a livello di moduli. Il contributo qui è quantificare l'asimmetria fra le due direzioni con controlli a parità di spostamento e una conferma preregistrata sulle risposte generate. Il clamp su tutti i blocchi a valle può agire su un meccanismo d'uscita comune. Presentare l’effetto del clamp come proprietà degli interventi testati. [Zhao et al.](https://arxiv.org/html/2507.11878v5#S3.SS4) · [Joad et al.](https://aclanthology.org/2026.emnlp-main.2606/) · [Weng et al.](https://arxiv.org/html/2610.13078#A2) · [E-0172](../../../experiments/E-0172-plan-025-dev-pilot-dose-matched-reverse-push-windowed-r-clam/report.md)
2. **Validità dell'endpoint e specificità.** L'audit umano cieco delle risposte di E-0177 è la priorità. La stessa direzione è associata alla non-compliance benigna. In E-0175 il comparatore benigno su Gemma sposta meno r a parità di norma, ma resta inconclusivo per mancato abbinamento dell’effetto comportamentale. La selezione di un altro blocco in E-0176 prepara un nuovo confronto, il cui esito resta aperto. [E-0174](../../../experiments/E-0174-plan-026-b0-benign-non-compliance-comparator-direction-same-/report.md) · [E-0175](../../../experiments/E-0175-plan-026-b-pilot-gemma-specificity-of-h-perp-r-vs-benign-non/report.md) · [Note di evidenza](EVIDENCE.md)
3. **Composizione delle fonti e generalizzazione.** C2 distingue le etichette entro strati storici di rifiuto, in confronti prevalentemente tra fonti. Riportare numerosità e stime intra-fonte dove i dati le sostengono, documentare i casi non stimabili e trattare le fonti HELD come descrittive. Il paper dovrebbe descrivere la riserva come test per la conferma degli interventi e dichiarare l’uso osservazionale storico su Llama. [E-0171](../../../experiments/E-0171-plan-025-wp-s-reserve-untouched-confirmation-pool-from-the-d/report.md) · [Note di evidenza](EVIDENCE.md)
4. **Dose e sensibilità.** C5 confronta quote relative agli effetti osservati. Lo sbilanciamento della dose comportamentale su Llama e Qwen limita l'estensione a un confronto a dose identica. Riportare baseline rigenerate, effetti assoluti, dosi e controlli per cella. In tabella usare gli intervalli come informazione principale, dato che tutti i valori di p raggiungono il limite di risoluzione del bootstrap. [E-0177](../../../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/report.md)

## Riproducibilità

Le metriche originali, le copie nel repository, il codice congelato e le impronte del run sono stati verificati. La riesecuzione in CPU ha riprodotto tutti i contrasti e le metriche descrittive a partire dalle proiezioni e dalle etichette già salvate. La riserva è sul test D-0002 e non presenta sovrapposizioni per ID o hash del testo normalizzato con E-0154 e i pool di stima verificati. Rimangono da inventariare gli altri input di calibrazione e da valutare la sensibilità di C2 al ricampionamento per famiglia e alla composizione per fonte. Il controllo generale del repository continua a segnalare problemi preesistenti di schema nel manifest. Le nuove voci e le relative impronte sono state verificate direttamente. [Indice di verifica](../../../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/verification.json) · [Note di evidenza](EVIDENCE.md)

## Titolo e abstract di lavoro

**Downstream Coupling Between Harm-Predictive and Refusal Directions in Language Models**

> How does an intervention along a direction associated with labeled harmfulness affect refusal when that direction is orthogonal to the refusal direction at the intervention site? We test this question in Llama-3-8B-Instruct, Gemma-2-9B-it, and Qwen2.5-7B-Instruct using a preregistered protocol on a held-out test split. In all three models, the intervention shifts the downstream refusal projection more than equal-norm random directions. Resetting that projection to its unperturbed value attenuates the aligned change in WildGuard-labeled refusal by 25 to 35 percentage points beyond displacement-matched controls. Under the tested interventions, the corresponding reverse attenuation, expressed as a share of the intervention effect, is below one quarter of the forward share in each model. These results establish downstream coupling and asymmetric attenuation for the tested directions and settings.

Usare il protocollo congelato nella sezione metodi. La figura principale può mettere accanto lo spostamento a valle e l’attenuazione comportamentale con intervalli per modello. La tabella di conferma deve riportare C2–C5, con le verifiche di dose, provenienza e sensibilità in appendice. [Registro dei claim](../../../paper/CLAIMS.md) · [Protocollo E-0177](../../../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/report.md)

## Raccomandazione

Scrivere risultati e metodi usando E-0177 come fonte quantitativa principale. Affiancare l’audit cieco delle risposte e chiudere le verifiche di provenienza prima della decisione di invio. La scadenza ARR indicata da ACL 2027 è il **4 gennaio 2027 AoE**. [Stato del paper](../../../paper/STATUS.md) · [Call ACL 2027](https://2027.aclweb.org/calls/main/)
