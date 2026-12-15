# Revisione del primo draft per ACL

## Valutazione

**Il risultato è da ACL, ma il PDF attuale è vulnerabile a un'obiezione sulla validità del claim centrale.** Le analisi dimostrano che le due direzioni interagiscono asimmetricamente sotto gli interventi studiati. Il draft attribuisce l'asimmetria al modo in cui il modello calcola naturalmente il rifiuto a partire dalla dannosità percepita. Per sostenere il risultato empirico e la novità del paper, riscriverei prima abstract, figura d'apertura, §§5.2–5.5 e conclusione. [PDF](<../../../Report (18).pdf>) · [Ledger dei claim](../../../paper/CLAIMS.md)

## Punti di forza

La domanda iniziale è chiara. Il disegno distingue ortogonalità al punto di iniezione, cambiamento della proiezione a valle e attenuazione del comportamento al ripristino. La conferma preregistrata su tre modelli, il confronto inverso e i controlli a parità di spostamento costituiscono il contributo principale. La Tabella 4 contiene i contrasti e gli intervalli utili a valutarlo. [E-0177](../../../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/report.md)

## Obiezioni critiche

1. **Il reset può agire su un meccanismo di uscita condiviso.** Le espressioni “models compute refusal partly from harm” e “the reverse experiment rules this out” promettono identificazione del meccanismo spontaneo e assenza di ritorno. Il reset su tutti i blocchi successivi può attenuare il comportamento agendo su una componente comune del rifiuto. In sviluppo, su Gemma, il controllo calibrato sulla sensibilità del log-odds attenua quanto il reset di r. La debolissima attenuazione nel verso opposto è un risultato relativo alle dosi testate. “At most 9%” descrive il massimo arrotondato delle stime puntuali, mentre l'incertezza arriva più in alto. Usare il contrasto preregistrato sulla quota relativa e riservare “harm-predictive” alla direzione costruita sulle etichette delle fonti. [P-009–P-011](../../../paper/CLAIMS.md) · [E-0172](../../../experiments/E-0172-plan-025-dev-pilot-dose-matched-reverse-push-windowed-r-clam/report.md) · [Joad et al.](https://aclanthology.org/2026.emnlp-main.2606/)
2. **Il risultato comportamentale dipende da WildGuard.** L'audit umano cieco è la priorità empirica. Verificare come i disaccordi tra annotatori e giudice si distribuiscono tra condizioni, e che effetto hanno sulla stima di attenuazione. Un accordo aggregato può nascondere errori sistematici tra condizioni. La specificità rispetto alla non-compliance benigna resta aperta e la composizione delle fonti incide sul readout. [Stato](../../../paper/STATUS.md) · [E-0175](../../../experiments/E-0175-plan-026-b-pilot-gemma-specificity-of-h-perp-r-vs-benign-non/report.md) · [E-0183](../../../experiments/E-0183-reviewer-2-cpu-checks-c2-within-source-and-by-wildguardmix-a/report.md)

## Annotazioni principali

| Dove | Revisione |
|---|---|
| Abstract, Fig. 1, §§5.2–5.5, §6 | Formulare la tesi in termini di perturbazione e di rifiuto come misurato da WildGuard. Rappresentare il verso inverso come più debole nel contrasto comportamentale, con un cambiamento misurabile anche nella proiezione. In §5.2 descrivere la finestra esplorativa su Llama come sensibilità all'intervento. |
| Fig. 3 e §5.1 | L'immagine mostra AUROC aggregate sulle righe di sviluppo, con token di lettura diversi per le due direzioni. Correggere la caption e l'interpretazione temporale. Separare il profilo descrittivo di E-0180 da C2 a rifiuto storico fissato. |
| Fig. 4 e §5.3 | Il C3 primario confronta la media allineata al blocco finale. Esplicitare che l'ortogonalità è imposta all'iniezione e aggiungere E-0181 come controllo post hoc della componente geometrica diretta. |
| Fig. 5 e §5.5 | Identificare l'immagine come analisi descrittiva post hoc E-0179 sul campione E-0177. Il calo su Qwen è visibile e il test preregistrato C5 riguarda l'attenuazione del rifiuto, che è un esito distinto dalla proiezione. |
| Tab. 1 e Tab. 4 | Mettere C3–C5 con intervalli nel corpo. La tabella per cella documenta eterogeneità e differenze di dose, quindi è adatta a un'appendice. Definire BC, BR, HC e HR usando le etichette storiche e distinguere la baseline rigenerata. |
| Eq. (2), (4), §4 e Appendice B | Esplicitare la rinormalizzazione della direzione proiettata prima del suo uso. Specificare che per la conferma il reset agisce in tutti i blocchi successivi. Distinguere le direzioni casuali di uguale norma per C3 dai controlli a spostamento appaiato per C4/C5. |
| Introduzione e Related Work | Dare a Wu e Zhao credito per il legame comportamentale già mostrato, citare Pan per l'interazione tra direzioni ortogonali e far risaltare il confronto bidirezionale preregistrato con ripristino e controlli appaiati. |

[Evidenze e riferimenti per ciascuna correzione](EVIDENCE.md)

## Riproducibilità e dettagli editoriali

Chiarire in Appendice A l'esposizione osservazionale storica della riserva di Llama. Specificare che la verifica degli input di calibrazione è parziale e che il bootstrap di C2 ricampiona righe, mentre il campione interventistico include al massimo una richiesta per famiglia. Ho letto il PDF, verificato le figure incorporate e confrontato i risultati con i report e lo scorer. La verifica del punteggio da output salvati è quella documentata dal progetto. [E-0171](../../../experiments/E-0171-plan-025-wp-s-reserve-untouched-confirmation-pool-from-the-d/report.md) · [Indice di verifica](../../../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/verification.json)

Sostituire il titolo provvisorio, risolvere i riferimenti `??` e la citazione di WildGuard. La bibliografia del PDF data Zhao al 2026, mentre i proceedings lo riportano come NeurIPS 2025. [PDF](<../../../Report (18).pdf>) · [Zhao, proceedings ufficiali](https://proceedings.neurips.cc/paper_files/paper/2025/hash/cd18539787d90e1d682d557c2c71b534-Abstract-Conference.html)

## Raccomandazione

Continuerei a puntare ad ACL main. Farei prima una revisione del claim, correggerei le didascalie e darei priorità all'audit umano. Per ICML rimane più importante mostrare robustezza rispetto alla stima delle direzioni e alle dosi, o produrre evidenza aggiuntiva per distinguere il percorso specifico dall'uscita comune.

Possibile formulazione per l'abstract:

> Across three instruction-tuned language models, perturbing a direction predictive of source harmfulness labels shifts a downstream refusal direction despite orthogonality at the intervention site. Restoring the refusal projection attenuates the induced change in WildGuard-labeled refusal beyond displacement-matched controls. Under the tested interventions, the reverse attenuation share is less than one quarter of the forward share in each model.

[Claim ledger](../../../paper/CLAIMS.md) · [Evidenza e fonti](EVIDENCE.md)
