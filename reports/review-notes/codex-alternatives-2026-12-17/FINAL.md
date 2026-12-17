# Linee nuove e alternative — esito del dibattito Claude/Codex (2026-12-17, pomeriggio)

Un round, chiuso con STATUS: AGREE. Testi: r1_claude.md, r1_codex.md. Mandato di Lorenzo: novità che ci distingua dalla
letteratura, niente "difesa della difesa", arrivare a qualcosa di solido da pubblicare. Nulla è stato lanciato.
Le decisioni spettano a Lorenzo.

## Diagnosi condivisa
- SOURCE CLAIM (Codex, testo completo): la localizzazione della decisione di rifiuto nei token del template è già nota
  (Leong et al. 2025 §3.3; Zhao et al. 2025 §3; RefusalTrace). E-0212/E-0215 aggiungono un intervento su una direzione
  specifica in quel punto, ma la localizzazione non può reggere il paper.
- FACT (E-0215): Q2 CONFIRMED su Llama e Qwen, PARTIAL su Gemma (.08, gap .065 [.015, .108]); asimmetria d'uso su tutti
  e tre; movimento quasi reciproco su Llama e Gemma. Nessun titolo "reverse null pulito su tre modelli".
- Scartate: F2 (jailbreak che conservano harm: già in Zhao e Safety Relay; W1 di E-0204 fallito) e F3 (via che non
  passa per r: residuo di un clamp a una coordinata nel solo prefill; Wollschläger ha già più direzioni di rifiuto).

## Linea principale — binding e spillover nei prompt con più richieste (10-11 GPU-h max)
- Claim (HYPOTHESIS): nel template post-istruzione, scambiare da solo il selettore o l'assegnazione del rischio agli slot
  inverte quale rischio governa il rifiuto, scambiarli insieme lo ripristina; in più un contributo identificabile dello
  slot scartato causa il rifiuto falso di una richiesta selezionata innocua.
- Precedenti (testo completo): Safety in Batches? (rifiuto totale vs selettivo, ma chiede di rispondere a tutto il
  batch; nessun intervento selettore x rischio dello slot, nessuna attribuzione causale dello spillover);
  Reblitz-Richardson (scambi causali tra gemelli a richiesta singola); Bao et al. (interchange da contrasti a istruzione
  singola). Rischio: una sostituzione dell'intero stato a TAIL può solo trapiantare una decisione già presa prima.
- Stato delle nostre prove: E-0207 gate fallito ma spillover .28-.42 vs .01 in BB (candidato endpoint); E-0208 si può
  risolvere copiando il selettore; E-0209 +3.07 nat su un surrogato al primo token, generazione patchata al blocco 8.
  Binding tardivo in risposte complete non ancora stabilito.
- Gate:
  1. 3 GPU-h, famiglie nuove su Llama e Gemma, ordine e formulazione del selettore bilanciati; la risposta selezionata
     deve dipendere dal payload (non copiabile dal selettore); crossover positivo; spillover >= 10 punti sopra BB e
     sopra la richiesta singola, CI appaiati sopra 0 su entrambi i modelli; codifica cieca delle risposte complete.
  2. 4-5 GPU-h, scambio fattoriale con harm complessivo fisso; interazione prevista su risposte tenute fuori.
  3. 3 GPU-h, intervento specifico sulla sorgente scartata: lo spillover cala, il rifiuto dannoso selezionato resta
     entro un margine preregistrato.

## Prima alternativa — rifiuto eccessivo da contesto documentale (5-7 GPU-h)
- Claim: a operazione richiesta e risposta sicura fissate, l'harm che viene dal documento alza causalmente il rifiuto
  falso tramite il template, e il suo contributo si separa dall'evidenza necessaria al compito.
- Precedenti (testo completo): Chu et al. (documenti dannosi x compiti innocui, comportamento); Maskey et al. (patching
  causale all'ultimo token del rifiuto eccessivo); Routing Calibration (teste di attenzione ipersensibili); AgentDojo,
  AgentSentry; XSTest, OR-Bench, CoCoNot. Manca l'attribuzione causale a uno span del documento a risposta fissa.
- Gate: 2 GPU-h di screening su due modelli (stesso gate dei 10 punti, comprensione verificata), poi 3-5 GPU-h di
  intervento sullo span; riusa hook e scoring di E-0209.

## Seconda alternativa — decodifica, steering e uso naturale (9-12 GPU-h)
- È la proposta A di stamattina, che Lorenzo non aveva adottato: Codex la tiene come ultima rete di sicurezza.
- Claim: la classifica degli stimatori di harm per decodifica a rifiuto fisso non predice quella per leva di steering
  né per contributo al gap naturale di rifiuto sotto ricampionamento.
- Base: E-0189, E-0206; precedenti Sadeghi & Becker, Zhao, Reblitz-Richardson.

## Albero decisionale
gate comportamentale binding (3 GPU-h) -> passa: paper binding | fallisce: gate contesto documentale -> passa e il
meccanismo regge: paper contesto | fallisce: confronto stimatori congelato (short paper).
INTERPRETATION (Claude): la linea dell'ultimo token resta scrivibile come Findings con E-0210..E-0215 in ogni ramo;
non richiede altre GPU.
