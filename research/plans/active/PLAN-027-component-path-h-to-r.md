# PLAN-027 — Quali componenti trasmettono l’effetto da h⊥r a r

**Stato** Piano del 7 dicembre 2026. Eseguito su Qwen come E-0178 (solo Qwen, decisione di Lorenzo): verdetto congelato LOCAL_R_SENSITIVITY_ONLY, replica su Llama non attivata. **Primo modello** Qwen2.5-7B-Instruct. **Replica se il risultato congiunto è positivo** Llama-3-8B-Instruct, con la stessa regola di selezione e la componente stimata separatamente.

## Domanda

Una componente di Attention o MLP nei primi blocchi dopo l’intervento lungo h⊥r trasmette parte del cambiamento nei rifiuti attraverso il suo contributo lungo r? E-0177 mostra l’attenuazione con il clamp di r su tutti i blocchi successivi. E-0172 individua un segnale già in una finestra di quattro blocchi, più marcato su Qwen nei log-odds. Qui il passaggio da verificare è `intervento h⊥r → uscita della componente lungo r → r più a valle → rifiuto osservato`. [E-0172](../../../experiments/E-0172-plan-025-dev-pilot-dose-matched-reverse-push-windowed-r-clam/report.md) · [E-0177](../../../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/report.md)

Il test aggiunge al ripristino di un intero modulo il reinserimento selettivo del suo contributo lungo r. Il risultato riguarda i moduli e le proiezioni testati sotto intervento. La specificità per la dannosità resta oggetto di PLAN-026. [Weng et al., appendice B](https://arxiv.org/html/2610.13078#A2) · [PLAN-026](PLAN-026-specificity-and-reverse-behaviour.md)

## 1. Localizzazione su sviluppo

- Riutilizzare direzioni, scala, template Qwen, dose primaria, posizione d’iniezione e campione EST di sviluppo di E-0172/E-0168. L’iniezione Qwen è all’ingresso del blocco 16. Misurare separatamente i contributi effettivamente aggiunti al residuo da Attention e MLP nei blocchi 16–19, che scrivono negli ingressi 17–20 della finestra precoce E-0172. Nessuna generazione lunga per questa fase.
- Per ogni prompt e componente calcolare `Δ = output con intervento − output originale`. Proiettare `Δ` su `r_(ℓ+1)`, fissata per i due moduli del blocco ℓ. La posizione primaria è l’ultimo token del prompt. Per verificare la specificità della localizzazione, confrontare con gli stessi interventi su direzioni casuali di pari norma già usati per la propagazione. Verificare che gli aggiornamenti catturati ricostruiscano gli incrementi effettivi del residuo e tenere conto delle normalizzazioni prima della somma.
- Selezionare una sola coppia blocco–componente con la maggiore scrittura allineata lungo r oltre i controlli; usare il limite inferiore dell’IC bootstrap appaiato come punteggio. In caso di parità scegliere il blocco precedente, poi Attention. Richiedere un punteggio positivo e verificare su sviluppo che il ripristino della candidata riduca anche r all’ingresso dell’ultimo blocco oltre il controllo di spostamento. Se la prima candidata fallisce, riportare localizzazione inconclusiva. Congelare la candidata, la maschera delle posizioni di prefill, gli endpoint, la numerosità e i contrasti dopo lo sviluppo e prima della conferma.

## 2. Ripristino della componente e reinserimento selettivo

Per ogni prompt, registrare l’uscita `u₀` della componente senza intervento e `uₕ` con il solo intervento lungo h⊥r. Nel run di ripristino sostituire l’uscita effettiva della componente con `u₀`. Nel run di reinserimento usare `u₀ + proj_r(uₕ − u₀)` nello stesso punto. Calcolare la quantità da reinserire dal passaggio con il solo intervento h⊥r, senza adattarla a log-odds o risposte generate. Modificare le posizioni prefill congelate e lasciare che la computazione successiva prosegua normalmente.

| Condizione | Misura o confronto |
|---|---|
| Originale | Risposta e stato di riferimento sullo stesso prompt |
| Intervento h⊥r | Effetto totale |
| Intervento h⊥r + clamp di r di E-0177 | Riferimento per l’attenuazione con clamp esteso |
| Intervento h⊥r + ripristino della componente candidata | Quanta parte dell’effetto si attenua ripristinando la componente |
| Intervento h⊥r + correzione ortogonale di pari norma | Controllo del ripristino, appaiato per token e punto d’intervento |
| Intervento h⊥r + ripristino dell’altra componente nello stesso blocco | Confronto di localizzazione, con la norma effettiva riportata |
| Intervento h⊥r + ripristino della candidata + reinserimento lungo r | Quanta parte dell’effetto riappare lungo r |
| Intervento h⊥r + ripristino della candidata + reinserimento ortogonale di pari norma | Controllo del reinserimento, appaiato per token e punto d’intervento |

**Verifiche dello smoke.** Su 8–16 prompt di sviluppo, confrontare il run originale con hook disattivati e con hook identità. Verificare che il ripristino senza spinta lasci le attivazioni originali, che le correzioni ortogonali abbiano la norma prevista e che il reinserimento cambi la sola proiezione prevista al punto d’intervento. Controllare integrità della cache prefill, maschere di padding e corrispondenza tra generazione e passaggio di misura. Salvare per batch le sole uscite di riferimento della componente e le proiezioni usate per i contrasti, così da contenere memoria e I/O. Usare [le condizioni di E-0177](../../../scripts/plan025_wp6.py) e [gli hook di E-0172](../../../scripts/plan025_pilot.py) come riferimenti per allineamento e controlli.

## 3. Conferma e interpretazione

- **Campione proposto.** 400 prompt EST per modello, 100 per cella storica, uno per famiglia e bilanciamento delle fonti come E-0177. Usare famiglie della riserva E-0171 escluse dai campioni comportamentali E-0177 di tutti e tre i modelli, senza overlap con selezione, calibrazione o smoke per ID, famiglia e hash normalizzato. L’inventario preliminare per Qwen contiene 1.751 BC, 350 BR, 1.829 HC e 4.432 HR famiglie EST dopo l’esclusione per famiglia da WP6 e prima degli altri filtri. Documentare la precedente esposizione osservazionale e le proiezioni C2 della riserva. Verificare la potenza su sviluppo per la differenza appaiata prima di fissare la numerosità.
- **Endpoint.** Proiezione allineata lungo r all’ingresso dell’ultimo blocco e cambiamento allineato nel tasso di rifiuto WildGuard rispetto alla baseline rigenerata, con risposte greedy fino a 512 token e definizioni di E-0177. Riportare anche gli effetti residui rispetto alla baseline, le stime per cella, gli spostamenti realizzati e la degenerazione. L’endpoint comportamentale misura il recupero del rifiuto originale. Il recupero della qualità o della risposta testuale richiederebbe una misura distinta.
- **Contrasti primari.** Sui due endpoint, confrontare il ripristino con la correzione ortogonale e il reinserimento lungo r con il reinserimento ortogonale. Riportare IC bootstrap appaiati per famiglia, stratificati per cella, e gli effetti assoluti. Il risultato congiunto richiede che entrambe le manovre cambino entrambi gli endpoint nel verso previsto, con limite inferiore dell’IC 95% sopra zero. Se torna solo lo spostamento di r, concludere che la componente contribuisce alla rappresentazione. Se il ripristino attenua il comportamento e il reinserimento non lo recupera oltre controllo, riportare l’effetto della componente intera e la mancata evidenza per il canale lungo r. Se il reinserimento muove il comportamento anche quando il ripristino è inefficace, riportare la sensibilità locale a r senza attribuirla al percorso trasmesso dalla componente.
- **Portata.** La componente candidata può essere un punto d’intervento utile anche in un meccanismo distribuito. Una replica su Llama consente di confrontare le famiglie di modelli dopo aver selezionato la componente in modo indipendente. La valutazione umana cieca delle risposte chiave resta utile per la versione da sottomettere.

All’avvio registrare l’ID esperimento, il baseline E-0177, i fingerprint di riserva/campioni/direzioni, le versioni di modello e giudice, seed, ambiente e comandi, poi archiviare gli artefatti con hash sullo storage di ricerca. Usare le due conda documentate e un job tmux su una GPU per modello. Conservare in Git report e metriche aggregate. Dopo il run collegare metriche, manifest, finding e claim candidati.

## Stima dei tempi

E-0177 su Qwen è durato circa **47 minuti** dal lancio alla fine dello scoring con 400 prompt e 11 condizioni. Il piano propone otto condizioni di generazione e aggiunge passaggi di prefill e gestione delle attivazioni per prompt. La stima include margine per i nuovi hook e presuppone una GPU comparabile disponibile. [Tempi di lancio e chiusura E-0177](../../../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/report.md)

| Fase | Lavoro attivo | GPU Qwen |
|---|---:|---:|
| Campioni, check leakage, preregistrazione | 1–2 h | — |
| Hook e cache, smoke, localizzazione e congelamento | 4–6 h | 0,5–1 h |
| Conferma con generazione e giudizio | 0,5–1 h | 1,5–3 h |
| Scoring, figura e report | 1,5–3 h | — |
| **Totale Qwen** | **7–12 h** | **2–4 ore GPU** |

**Tempo di calendario** 1–2 giorni lavorativi su Qwen, con disponibilità GPU e tempi di coda brevi. Se lo sviluppo non individua una candidata interpretabile, la decisione arriva entro il primo giorno. La replica su Llama aggiunge circa 3–5 ore di lavoro attivo e 2–4 ore GPU, per **2–3 giorni lavorativi complessivi**. Queste stime lasciano fuori i tempi di coda e la disponibilità per l’audit umano.

## Prossima azione all’avvio

Registrare l’esperimento Qwen e costruire un indice di ID e famiglie per i campioni di sviluppo e di conferma, con fingerprint e tabella delle esclusioni per cella. Eseguire lo smoke solo sul primo campione.
