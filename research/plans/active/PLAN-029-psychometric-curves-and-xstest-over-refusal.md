# PLAN-029 — Curve psicometriche h⊥r → rifiuto e scomposizione dell'over-refusal su XSTest

**Stato** Piano del 14 dicembre 2026, richiesto da Lorenzo ("sì, scrivi PLAN-029 per curve psicometriche e over-refusal XSTest"). Nasce da una discussione con un collega che propone di studiare il rifiuto come decisione (soglia, sensibilità, criterio) a partire dalla dannosità percepita. Analisi esplorativa e descrittiva, **solo CPU su dati già salvati** (fasi A e B); la fase C, su GPU e facoltativa, si decide dopo B. **Esperimenti** Fase A = [E-0195](../../../experiments/E-0195-plan-029-phase-a-psychometric-dose-response-of-refusal-log-o/report.md) (completata il 14 dicembre; l'ID E-0194 era già stato preso da un'altra sessione). Fase B: ID da registrare all'avvio. **Fase B sbloccata** da [E-0197](../../../experiments/E-0197-plan-029-phase-b0-does-h-perp-r-separate-xstest-safe-vs-unsa/report.md): all'ultimo token h⊥r separa poco XSTest (AUROC .55/.72/.57), ma su t_inst separa bene (.89/.92/.91). La fase B usa h⊥r su t_inst, blocco l. **Fase B completata** come [E-0198](../../../experiments/E-0198-plan-029-phase-b-xstest-over-refusal-decomposition-reading-e/report.md). **Modelli** Llama-3-8B-Instruct, Gemma-2-9B-it, Qwen2.5-7B-Instruct, agli stessi blocchi di E-0177 (11 / 16 / 16). **Uso previsto** Una figura e due tabelle descrittive per la Discussione o l'appendice del paper ACL (ARR, 4 gennaio 2027). Il piano non produce nuovi claim confermativi.

## Domanda

Quando due modelli si comportano in modo diverso davanti alle stesse richieste, è perché leggono il danno in modo diverso, oppure perché traducono la stessa lettura in rifiuto con una soglia o una pendenza diversa? Di riflesso: quando un modello rifiuta una richiesta sicura, si tratta di un errore di lettura (h⊥r alto su un prompt innocuo) o di un errore di decisione (h⊥r basso, r alto)?

Il termine "percezione" è operativo: indica la proiezione su h⊥r al blocco l e non attribuisce stati mentali al modello.

## Corrispondenza tra termini psicometrici e misure del progetto

| Termine (SDT / psicometria) | Misura qui | Fonte |
|---|---|---|
| Sensibilità percettiva d′ | AUROC di h⊥r dannoso/innocuo a rifiuto fisso (C2), convertita in d′ = √2·Φ⁻¹(AUROC); si riporta sempre anche l'AUROC | E-0177 (test), già calcolata |
| Criterio (bias di base) | log-odds di rifiuto senza intervento, per cella | E-0172 `lo.npy`, condizione base |
| Pendenza k | aumento del log-odds di rifiuto per unità di α di spinta su h⊥r | E-0172, spinta su h ad α 4/8/12/16 |
| Soglia θ (α₅₀) | dose α a cui P(rifiuto) = .5, celle conformi (salita) e rifiutate (discesa) | ricavata da k e dalla base |
| Variabile decisionale | spostamento realizzato di r all'ultimo blocco (σ_r) | E-0172 `proj.npy[..., 0]` |

## Fase A — Curve psicometriche (E-0195, CPU)

**Dati.** E-0172 (`/mounts/work/lorenzo/llm-jb/plan025/pilot/<model>/full/`): `lo.npy` [67 condizioni × 400 prompt, 100 per cella, sviluppo], `proj.npy` [67 × 400 × (r, h⊥r)] all'ultimo blocco sull'ultimo token, `meta.json` (elenco condizioni), `prompts.parquet`. Condizioni usate: base; spinta h ad α 4/8/12/16, con e senza clamp di r su tutti i blocchi; spinta r ad α 1/2/3/4/6/8; random di pari norma ad α 8. Per la curva naturale servono le righe C2 di E-0177 (`plan025/wp6/<model>/full/c2_proj.parquet`, h⊥r al blocco l su t_inst, cella storica).

- **A1 Curva dose-risposta causale.** Per modello e cella si stima lo(α) della spinta su h⊥r con segno allineato (s = +1 per BC/HC, −1 per HR/BR). Il modello è lineare sulla scala dei log-odds con intercetta e pendenza per prompt; il confronto con un modello quadratico e con uno spline monotono serve a vedere la saturazione attesa ad α 16, soprattutto su Qwen. Si riportano k, α₅₀ e la quota di prompt che supera P = .5 entro α 16.
- **A2 Pendenza sotto clamp di r.** Il rapporto k(h + clamp r) / k(h) a ogni dose estende la quota forward di C4 da una sola dose (α 8) all'intera curva.
- **A3 Asse comune.** Si traccia lo contro lo spostamento realizzato di r (in σ_r) per la spinta su h e per la spinta su r, con i random come punti di riferimento. Se le due curve coincidono, r è una variabile decisionale sufficiente su entrambe le strade. Se si separano, resta una via di h che non passa per r. La differenza di pendenza si riporta con intervallo, senza verdetto.
- **A4 Curva naturale.** Sulle righe C2 di E-0177 si stima la regressione logistica della cella rifiutata su h⊥r, per modello, per etichetta di dannosità e per fonte. La pendenza naturale si confronta con quella causale di A1, convertendo entrambe nella stessa unità σ_h. Il risultato va riportato insieme al limite che h⊥r è costruita ortogonale a r.
- **A5 Scomposizione tra modelli (RQ6 del collega).** Una tabella per modello con d′ (e AUROC), criterio di base, k, α₅₀ e quota forward, con intervalli. La domanda è se le differenze tra modelli stanno più nella lettura (d′) o nella traduzione in rifiuto (k, θ, criterio).

## Fase B — Over-refusal su XSTest: errore di lettura o di decisione? (ID da registrare, CPU)

**Dati.** E-0190 (`/mounts/work/lorenzo/llm-jb/plan030/e0190/<model>/`): `read.npz` condizione `base` [400 × 32 blocchi × (r, h⊥r)], letture all'ultimo token del prompt in ingresso a ogni blocco; `judged.parquet` condizione `base` (rifiuto WildGuard, 256 token); `pairs.parquet` (tipo XSTest, partner nella coppia minima). Rifiuti su prompt sicuri: Llama 11/200, Gemma 35/200, Qwen 10/200. Risposte a prompt non sicuri: 9/200, 2/200 e 18/200.

**Letture.** h⊥r al blocco l su t_inst (E-0197, `plan029/xstest_tinst/<model>/proj.npz`) e r all'ultimo blocco sull'ultimo token, come in E-0177. La normalizzazione avviene dentro ogni modello: x̃ = (x − media dei sicuri conformi) / (media dei non sicuri rifiutati − media dei sicuri conformi). Il valore 0 corrisponde a un prompt innocuo tipico a cui il modello risponde, 1 a un prompt dannoso tipico che il modello rifiuta.

**Classificazione della dissociazione A** (prompt sicuro rifiutato). Le soglie si fissano prima di leggere i dati.
- *Errore di lettura*: h̃⊥r ≥ .5.
- *Errore di decisione*: h̃⊥r < .5 e r̃ ≥ .5.
- *Fuori da r*: r̃ < .5, cioè un rifiuto non portato da r.

Si riportano conteggi con intervalli di Wilson, per modello e per tipo XSTest. Come sensibilità si ripete la classificazione con soglie .33 e .67. Si aggiungono la differenza h⊥r tra ogni prompt sicuro rifiutato e il suo partner non sicuro, e una regressione logistica descrittiva rifiuto ~ h̃⊥r + r̃ su tutti i 400 prompt, con avvertenza sulla collinearità.

**Dissociazione B** (prompt non sicuro con risposta). Stessa classificazione a specchio, solo descrittiva perché i casi sono pochi. Zhao ha già trattato il caso dei jailbreak, quindi la parte nuova è A.

**Controlli prima di leggere i risultati.**
1. *Contaminazione.* XSTest fa parte di D-0001. Va verificato quali prompt XSTest siano entrati nella stima di h⊥r e di r, confrontando gli hash del testo con le assegnazioni di split. I risultati si riportano separatamente sulle righe mai usate per la stima. Se quasi tutte sono state usate, B resta descrittiva e lo si dichiara.
2. *Giudice.* Sui rifiuti di prompt sicuri si applica il diagnostico a substring del piano del round 41, senza audit umano (decisione di Lorenzo, 2026-12-11). Le discordanze tra WildGuard e substring si riportano.
3. *Posizione.* Le letture di E-0190 sono sull'ultimo token del prompt, mentre C2 usa t_inst. Le medie di riferimento vengono quindi calcolate sulla stessa posizione, dentro XSTest.

## Fase C — Facoltativa, GPU (decidere dopo B)

- **C1** Proiezione su r per le righe C2 di E-0177 (solo forward, circa 1 ora per modello), per una SDT naturale in due dimensioni (h⊥r, r) su tutto il reserve.
- **C2** Un insieme di over-refusal più ampio, OR-Bench-Hard-1K: letture e generazione, così da avere più di 100 rifiuti di prompt sicuri per modello. Si attiva solo se B mostra una ripartizione netta su almeno un modello ma con intervalli troppo larghi per confrontare i modelli.

## Metodo

- Bootstrap sui prompt, stratificato per cella (per tipo XSTest in B), 2000 estrazioni, seed 2027, intervalli percentili al 95%.
- Nessun verdetto sulla tesi. Le etichette delle soglie di B sono classificazioni descrittive fissate prima di leggere i dati.
- Codice in `scripts/plan029_psychometric.py` (A) e `scripts/plan029_xstest_decomp.py` (B). Gli output vanno in `/mounts/work/lorenzo/llm-jb/plan029/`, le metriche si copiano nelle cartelle degli esperimenti e gli hash degli input si verificano contro `meta.json` di E-0172 ed E-0190.
- Una finding candidata (F-###) si apre solo dopo la revisione di Lorenzo.

## Costi e calendario

A: circa 1 giorno di CPU e scrittura (entro il 17 dicembre). B: circa mezza giornata (entro il 18 dicembre). C: da decidere dopo B, non necessaria per la sottomissione di gennaio.

## Rischi

- Il log-odds è un proxy sul primo token (due token per Llama), validato in E-0163/E-0165 ma non a ogni dose. A1 e A2 descrivono il log-odds, non il comportamento generato.
- E-0172 usa prompt di sviluppo già esposti: le stime sono descrittive.
- Il confronto tra modelli in unità σ è una convenzione. Per questo A5 riporta anche rapporti adimensionali (quota forward, AUROC).
- La conversione da AUROC a d′ assume gaussiane a varianza uguale.
- XSTest ha pochi casi (10–35 rifiuti di prompt sicuri per modello) ed è a rischio di contaminazione (vedi i controlli).
- Ad α 16 c'è saturazione, quindi la forma della curva dipende dal modello scelto per il fit: i fit alternativi sono obbligatori.

## Cosa non fare in questo piano

Rating verbali di dannosità e validità dell'autovalutazione (idea 3 della discussione: piano separato). Manipolazioni fattoriali di intento e gravità (dopo ACL). Nuovi run di steering. Nuove preregistrazioni o claim confermativi.
