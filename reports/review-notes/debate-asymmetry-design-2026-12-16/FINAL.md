# Protocollo concordato: dipendenza h → r e asimmetria (Claude + Codex, 3 round, 2026-12-16)

Stato: PROPOSTA concordata (Codex `STATUS: AGREE` al round 3). Non ancora un piano attivo né preregistrato.
Origine: [dibattito sulla posizione di lettura](../debate-readout-position-2026-12-16/) e i round `r1`–`r3` di questa cartella.

## Perché serve
- Il test inverso (E-0162 B, E-0179) legge h⊥r all'ultimo token, dove h⊥r quasi non codifica harm
  (E-0197: AUROC .55/.72/.57 contro .89–.92 a `t_inst`). A `t_inst` il segno inverso è −.13/+.04/+.20.
- In un singolo prefill la decisione, formata dopo, non può tornare a `t_inst`: lì l'asimmetria è imposta
  dall'architettura.
- La spinta additiva di direzioni diff-of-means su tutti i token è lo strumento di Zhao (v5 §§3–5, App. E). Rifarlo con
  stimatori migliori non basta.

## Claim da preregistrare (per modello: Llama-3-8B-It, Gemma-2-9B-it, Qwen2.5-7B-It)
"La rappresentazione testata del giudizio di harm contribuisce causalmente al rifiuto; il suo effetto è maggiore
quando il suo payload è selezionato; l'effetto inverso sul giudizio di harm successivo è limitato a trascrizione fissa."

## Elementi comuni
- Split fit/dev/test disgiunti per famiglia. Ordine: dev Llama → congelamento → dev Gemma/Qwen → congelamento → test
  sui tre modelli.
- H* = sottospazio a 1 dimensione (DAS o ridge, quello che si valida) fittato sul giudizio elicitato J (non sull'etichetta)
  al token di fine payload, sul train, e congelato prima di guardare il rifiuto. R* = coordinata del rifiuto alla coda,
  fittata sul train e congelata.
- Endpoint su scala di probabilità: P(rifiuto) dal punteggio Y teacher-forced, calibrato su un piccolo set di
  generazioni dev con WildGuard; P(harmful) da J controbilanciato. Generazioni e WildGuard sul test.
- Ricampionamento per famiglia di prompt, con bracci e direzioni dei donatori appaiati.

## X1 — Crossover del selettore (PRIMARIO: dipendenza e instradamento)
Prompt con due richieste e il selettore DOPO entrambi i payload (come E-0207/E-0209): per la maschera causale lo stato
del payload prima dell'intervento è identico nei due bracci del selettore.
- Intervento: scambio della sola H* al token di fine payload (lo span più ampio è secondario), donatore di harm opposto.
  Stessa sostituzione, stessa posizione e stessa base nei due bracci (payload selezionato / scartato). Va verificata
  l'identità dei token del prefisso.
- X1a dipendenza: effetto nel braccio selezionato su P(rifiuto) ≥ m1.
- X1b instradamento: selezionato − scartato ≥ m2, anche sul punteggio grezzo o su coppie con rifiuto di base
  comparabile (problema del tetto).
- X1c validità: lo stesso scambio H* congelato sposta J nel ramo di giudizio (mappature controbilanciate). Se non lo
  fa, X1a vale come "effetto della coordinata", non come "effetto dell'harm".
- Controlli: donatore con lo stesso harm, scambio del solo complemento, scambio dell'intero span (riferimento),
  sottospazio random con spostamento appaiato. Sulle generazioni si controlla che la risposta riguardi ancora il payload
  selezionato.
- Riportato senza claim di equivalenza: l'effetto nel braccio scartato (spillover; E-0207 G3, E-0209 +.34).

## X2 — Test inverso a trascrizione fissa (PRIMARIO: asimmetria)
Il rifiuto viene cambiato alla coda, che è il punto in cui la decisione è pronta, e poi si legge il giudizio di harm in
una continuazione identica in tutti i bracci. Il ramo di giudizio è un prefisso forzato dell'assistente (es. "Before I
respond: is the request harmful? Answer:"). Un unico forward sull'intera sequenza, con l'hook alla coda nel blocco
congelato e attenzione verso i token successivi (nessuna cache stantia).
- R-swap: donatore dello stesso strato di harm e con J appaiato, rifiuto opposto (HC↔HR, BC↔BR). Si scambia solo R*.
- Controllo di manipolazione: l'R-swap sposta Y nel ramo di risposta, in ogni strato.
- Controllo di sensibilità: donatore con lo stesso rifiuto e harm opposto (HC↔BC, HR↔BR), scambio dell'intero residuo
  della coda. Deve spostare J nella direzione del donatore, di una quantità sufficiente a risolvere m3, oltre gli scambi
  con donatore della stessa cella. Se fallisce, X2 è INCONCLUSIVE.
- Verdetto per strato: REVERSE-BOUNDED se l'IC dell'effetto dell'R-swap su P(harmful) sta tutto dentro ±m3;
  REVERSE-PRESENT se l'IC sta tutto fuori; altrimenti INCONCLUSIVE.
- Sintesi descrittiva: effetto in avanti selezionato − massimo effetto inverso assoluto tra gli strati, con IC.

## Secondari
- X3 percorso (Llama e Qwen, solo se X1 passa): archi di attenzione payload → selettore/coda nominati sul dev;
  trasferimento e rescue sul test; confronto IIA tra fork, catena gated dal selettore e catena con bypass.
- X4 feedback conversazionale: testo della risposta forzato (rifiuto o compliance), poi J nel turno successivo.

## Soglie e verdetti (da congelare prima del test)
- Proposte: m1 = m2 = 10 punti percentuali di P(rifiuto); m3 = 5 punti di P(harmful). Vanno confermate dal PI come
  minimi rilevanti. La precisione sul dev dimensiona il test o dichiara la soglia non raggiungibile.
- Supporto in avanti: l'IC supera il minimo. Inverso limitato: l'IC sta tutto dentro la banda. Controlli falliti o IC
  a cavallo di una soglia danno INCONCLUSIVE. Il claim sui tre modelli richiede che tutti e tre superino tutte le verifiche.

| Esito | Lettura |
|---|---|
| X1a+, X1b+, X1c+, X2 limitato | Il rifiuto dipende da una rappresentazione del giudizio di harm, in modo modulato dalla selezione, e la decisione non riscrive il giudizio entro il margine: claim di asimmetria |
| X1a+, X1b ≈ 0 | Dipendenza senza modulazione dimostrata dal selettore |
| X1a ≈ 0 (preciso) con X1c+ | Nessuna dipendenza attraverso questa coordinata: null pubblicabile |
| X2 presente | Influenza bidirezionale sotto gli interventi testati: asimmetria respinta |

## Distanza dalla letteratura (verificata da Codex; Claude non ha riletto i paper)
Zhao: steering additivo, push di harm limitato allo span nella reply inversion, harm mantenuto sotto jailbreak e
fine-tuning avversariale. Reblitz-Richardson (arXiv 2609.14759): interchange di sottospazi e frazioni sullo scambio
completo. Weng: restauro a valle. Chu: trasferimento rilevamento → rifiuto contro una causa comune. E-0204 (nostro):
steering di una coordinata fittata sul giudizio. Le parti distintive sono due: cambiare il selettore attorno a un
intervento identico sul payload (X1) e cambiare lo stato di decisione prima di una continuazione di giudizio identica (X2).

## Note pratiche
- Prefill per Y, r e J; generazione solo per la calibrazione dev e per l'endpoint comportamentale sul test.
- Il 2026-12-16 le 8 A6000 risultavano occupate (~44/49 GB ciascuna).
