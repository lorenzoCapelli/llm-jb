# Strategia di novità — esito del dibattito Claude/Codex (2026-12-17)

Due round, chiusi con STATUS: AGREE. Testi: r1_claude.md, r1_codex.md, r2_claude.md, r2_codex.md. Riguarda il mandato di
Lorenzo: allontanarsi dai lavori già pubblicati. Nulla è stato lanciato. Le decisioni spettano a Lorenzo.

## Diagnosi condivisa (INTERPRETATION)
Il titolo attuale («ortogonale non vuol dire indipendente; h alimenta r, in modo asimmetrico») è ormai atteso.
Wollschläger lo anticipa sul piano concettuale. Zhao, Safety Relay, Kwon, Chu, Weng §B.2, DDI e HARC lo coprono sul
piano empirico. Restano difendibili gli estimandi e i controlli: stima a rifiuto fissato, controlli per spostamento,
rapporto inverso/diretto .054/.003/.114, conferma preregistrata su tre modelli.

## Proposta A: nuovo titolo del manoscritto, «decode / steer / use»
- Tesi: per una direzione di harm tre proprietà si separano: quanto decodifica harm a rifiuto fissato, quanto sposta
  il rifiuto quando viene spinta, quanta parte del segnale di rifiuto naturale trasporta nel modello intatto.
- Evidenze già disponibili: E-0189 (ricetta Zhao, AUROC .52-.68 contro .84-.89 della nostra, ma riproduce C3-C5).
  E-0177/E-0204 (leva forte sotto spinta) contro E-0206 (quota naturale .17/.14/.18; h_P aggiunge al massimo .02).
  L'asimmetria C5 diventa la misura dell'asse steer, non il titolo.
- Titolo proposto da Codex: *Across three instruction-tuned models, directions that differ sharply in how well they
  decode harm within refusal strata can still steer refusal, while strong steering leverage can coexist with a modest
  contribution to the unsteered refusal-projection gap.*
- Lavoro nuovo minimo (circa 3-4 GPU-h per modello, più le eventuali generazioni):
  1. Tabella 2 x 3 con la nostra direzione e quella Zhao (vettori esatti di E-0189). CoCoNot resta come controllo.
  2. Misura primaria di «use»: attenuazione del gap dopo ricampionamento del coordinate naturale da una distribuzione
     donatrice comune alle due celle. Lettura su r tardivo e sui log-odds del rifiuto. IG resta secondario, con la
     baseline originale e con una baseline appaiata per fonte. Riportare le variazioni assolute insieme alle quote.
  3. Tutto per fonte, con WildGuardMix tenuta fuori. Uno steering su fonte esclusa richiede un nuovo pannello.
- Precedenti da distinguere esplicitamente (SOURCE CLAIM, verificati da Codex): Sadeghi & Becker (dissociazione probe/steering,
  ma su verità e sentiment), Llorente-Saguer (readout di harm dipendenti dal protocollo), Makelov (percorsi dormienti),
  Cheng (IG sull'effetto *iniettato*, non sul gap naturale). RefusalTrace e Harm-Recognition-to-Refusal-Gap
  (ICLR'27) sono visti solo tramite abstract: rischio di priorità da tenere d'occhio.
- Il risultato che convincerebbe uno scettico: una direzione cambia molto il rifiuto generato quando viene spinta
  (validato da umani), ma pareggiarne il coordinate naturale fra celle appaiate toglie solo una parte modesta del gap.
  Il pattern deve essere paired e valere su tre modelli.
- WP-B (audit umano) resta in parallelo ed è il rischio principale per C4-C5.

## Proposta B: P3, binding nei prompt con più richieste (secondo paper candidato)
- Margine di novità rispetto a Safety in Batches, Reblitz-Richardson e Bao: un risultato fattoriale. Scambiando
  separatamente lo stato del selettore e quello del rischio dello slot cambia quale richiesta viene servita o
  rifiutata. Ogni scambio singolo inverte la decisione prevista, quello congiunto la ripristina.
- Va fatto dopo A. Circa 10 GPU-h su Llama e Gemma con famiglie nuove, ordine e formulazione del selettore bilanciati,
  controlli BB e a richiesta singola, codifica cieca delle risposte complete. Il gate di E-0207 è fallito, quindi il
  primo checkpoint è l'attribuzione comportamentale. Si procede solo se l'interazione regge su entrambi i modelli.

## Cosa fermare
- Nuove serie di spinte su varianti di h (stile E-0210..E-0212). Il risultato al token nativo resta come qualificazione.
- P1 come titolo («molte direzioni convergono») è affollato e fornisce solo i comparatori. P2 aspetta un endpoint di
  riconoscimento validato. P4 serve solo per il framing.
