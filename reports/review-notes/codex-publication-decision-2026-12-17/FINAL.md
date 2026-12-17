# Decisione sulla long paper — esito del dibattito Claude/Codex (2026-12-17, due round)

Testi: r1_claude.md, r1_codex.md, r2_claude.md, r2_codex.md. STATUS: AGREE. Nulla lanciato. Sostituisce, per il filone
ultimo token, i piani di FINAL_longpaper.md (codex-novelty-strategy-2026-12-17): X4 nuovo, X5b, X6, X7 tagliati.

## Tesi da guadagnare
Nelle stesse posizioni post-istruzione, una direzione predittiva di harm (u, stimata a rifiuto fissato) e la direzione
di rifiuto r si muovono a vicenda, ma lo spostamento inverso ha un effetto strettamente limitato sul rifiuto generato.
Novità: mediazione in avanti esiste (RefusalTrace, Weng, Chu). Nuovo: un trasferimento inverso misurabile con effetto
sul comportamento limitato, sotto l'intervento che lo produce, sulla stessa coppia e nelle stesse posizioni, held-out,
più una spiegazione (sensibilità a valle).

Correzione (verificata sul testo, arXiv 2502.17420 v2, §2, §6.1, Fig. 6-8, 2026-12-17): Wollschläger et al. mostrano
soprattutto che più direzioni di RIFIUTO ortogonali mediano ciascuna il rifiuto (Fig. 7-8, "multiple independent
mechanisms"). Il movimento reciproco c'è solo come risultato secondario (Fig. 6): ablando a tutti i livelli una di due
direzioni di rifiuto ortogonali (RDO-perp e la DIM di Arditi) cala il coseno dell'altra nei livelli tardivi, in entrambi
i versi. Non c'è una direzione di harm separata (tutte ottimizzate sullo stesso obiettivo di rifiuto), solo ablazione e
coseno (nessuna spinta dosata), e nessun reset/clamp di una direzione misurando l'effetto dell'altra sul rifiuto
generato: nessuna distinzione movimento/uso. Rischio per il related work: §2 chiama la DIM "harmfulness direction";
va detto che la DIM confonde harm e rifiuto, mentre u è stimata a rifiuto fissato (E-0214).

## Piano (7-11 GPU-h A6000 + annotazione)
1. Gate di posizione su Llama (~100 prompt dev, 0.5-1 h): ultimo token vs 5 token post-istruzione, stessa maschera per
   spinte e reset. Passa se entrambe le spinte spostano il rifiuto >= 10 punti, l'attenuazione in avanti supera i
   controlli e entrambi i trasferimenti sono misurabili (IC fuori da ±0.10 SD). Ultimo token se passa, altrimenti span;
   nessuno dei due: stop GPU nuove.
2. Calibrazione sui 3 modelli (2-3 h): dosi a pari norma per il trasferimento, effetti dei bracci di reset pareggiati
   entro 5 punti, controlli pareggiati sullo spostamento realizzato; congelare dose primaria, una seconda dose, un
   controllo su token precedente. Meno di 2 modelli calibrati: stop.
3. Sensibilità a valle (0.5-1 h): a un blocco prefissato, modifiche di pari ampiezza lungo u e r su stati puliti e
   modificati; le pendenze locali predicono i reset a un blocco; verifica su un sottoinsieme di generazioni. Supporto se
   limite superiore del rapporto sensibilità inversa/diretta < 1 in entrambi gli stati e le predizioni tornano.
4. Conferma congelata su famiglie E-0171 non esposte + audit umano cieco (4-6 h). Un modello conta se: dose pareggiata,
   entrambi i trasferimenti, attenuazione in avanti oltre i controlli, limite superiore 95% < .25 per attenuazione
   inversa/diretta e < 5 punti per l'effetto assoluto del reset inverso.

Tagliati: X4 nuovo (CoCoNot), X5b, X6 (jailbreak), X7, ogni nuova variante di h. CoCoNot, Zhao, E-0177 in appendice.

## Tabella degli esiti
| Esito | Cosa scriviamo | Target |
|---|---|---|
| Nessuna posizione passa o < 2 modelli calibrati | risultato ibrido held-out (E-0177) + limite di posizione/calibrazione | Findings |
| 3 modelli qualificati, sensibilità supportata in >= 2 | movimento reciproco ed effetto inverso limitato, 3 modelli | Main |
| esattamente 2 qualificati, sensibilità supportata in entrambi | dissociazione su 2 modelli, il terzo come confine | Main |
| >= 2 qualificati ma sensibilità contraddice o non passa | dissociazione, meccanismo irrisolto | Findings |
| trasferimento inverso trascurabile, < 2 qualificati | accoppiamento in avanti + limiti inversi per modello | Findings |
| bound di attenuazione in < 2 modelli | quali effetti replicano | Findings |
| effetto nuovo fallisce o l'audit lo ribalta | localizzazione fallita + evidenza ibrida | Findings se l'ibrido regge, altrimenti report interno |

P(Main) / P(Findings) / nessuno: 35% / 45% / 20% (giudizio editoriale, condizionato all'esecuzione del piano).
