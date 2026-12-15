# ACL o ICML per il paper su dannosità e rifiuto

## Valutazione

**Punterei ad ACL 2027 come long paper. ACL main è possibile, con Findings come esito realistico. ICML è in scope e oggi è la scommessa più ambiziosa.** È una valutazione editoriale basata sulla proposta, sull'abstract e sui risultati disponibili. La qualità del manoscritto completo resta da valutare. [Stato del paper](../../../paper/STATUS.md) · [ACL 2027](https://2027.aclweb.org/calls/main/) · [ICML 2027](https://icml.cc/Conferences/2027/CallForPapers)

## Punti di forza

Il risultato distintivo è il **confronto in entrambe le direzioni, con controlli a parità di spostamento e conferma su tre modelli**. La perturbazione lungo la direzione predittiva delle etichette di dannosità sposta il segnale di rifiuto a valle anche al netto dell'effetto geometrico diretto. Il ripristino di quel segnale attenua il cambiamento comportamentale attribuito da WildGuard. L'attenuazione relativa inversa è molto più piccola alle dosi testate. [P-009–P-011](../../../paper/CLAIMS.md) · [F-035](../../../research/FINDINGS.md) · [E-0177](../../../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/report.md) · [E-0181](../../../experiments/E-0181-e-0177-c3-net-of-the-direct-geometric-component-reviewer-che/report.md)

## Obiezioni decisive

1. **Novità.** Zhao ha già mostrato che una direzione associata alla dannosità può indurre rifiuto. Pan ha già misurato l'effetto di direzioni ortogonali secondarie sulla componente dominante del rifiuto. Il confronto bidirezionale con un endpoint comportamentale e controlli appaiati va esplicitato già nell'introduzione. Per ICML darei priorità a dimostrare la stabilità del risultato rispetto alla stima delle direzioni e alla dose. [Zhao et al.](https://arxiv.org/abs/2507.11878) · [Pan et al.](https://proceedings.mlr.press/v267/pan25f.html)
2. **Validità dell'endpoint.** L'audit umano cieco delle risposte E-0177 è il controllo più immediato per capire se WildGuard misura lo stesso effetto che vedono gli annotatori. La non-compliance benigna resta una spiegazione in parte compatibile con le evidenze. [Stato del paper](../../../paper/STATUS.md) · [Piano WP-B](../../../research/plans/active/PLAN-025-main-conference.md)
3. **Interpretazione del ripristino.** L'intervento su tutti i blocchi a valle può agire su un meccanismo di uscita condiviso. La conclusione sostenibile è un'asimmetria degli effetti misurati sotto gli interventi testati. Una spiegazione meccanicistica più precisa aumenterebbe l'interesse per ICML. [E-0177](../../../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/report.md) · [Joad et al.](https://aclanthology.org/2026.emnlp-main.2606/) · [Weng et al.](https://arxiv.org/abs/2610.13078)

## Annotazioni per il manoscritto

- **Introduzione e risultati.** Aprire con accoppiamento a valle e attenuazione asimmetrica. Per C3 mostrare il controllo geometrico di E-0181. Per C4 e C5 riportare effetti e intervalli confermativi, con le differenze di dose in appendice. [Figure e tabelle](../../../paper/README.md) · [E-0181](../../../experiments/E-0181-e-0177-c3-net-of-the-direct-geometric-component-reviewer-che/report.md)
- **Readout C2.** Usarlo per motivare l'intervento e riportare i risultati entro la singola fonte dove stimabili. La sensibilità alla fonte limita la generalizzazione. [E-0183](../../../experiments/E-0183-reviewer-2-cpu-checks-c2-within-source-and-by-wildguardmix-a/report.md)

## Riproducibilità e raccomandazione

Il replay del punteggio da proiezioni ed etichette salvate è documentato. Restano da chiudere l'audit umano e la provenienza completa degli input di calibrazione. La riserva ha avuto esposizione osservazionale storica su Llama. Gli esiti comportamentali dei controlli E-0184 ed E-0185 sono ancora assenti dai report consultati. [Indice di verifica](../../../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/verification.json) · [Fonti e verifiche](EVIDENCE.md)

Sceglierei il ciclo ARR del **4 gennaio 2027 AoE** e darei priorità all'audit umano e alla distinzione puntuale da Zhao e Pan. ICML ha scadenza abstract il **14 gennaio** e paper il **22 gennaio 2027 AoE**. La policy esclude di avere lo stesso lavoro contemporaneamente in revisione presso ARR e ICML. [ACL 2027](https://2027.aclweb.org/calls/main/) · [Policy ARR](https://aclrollingreview.org/cfp) · [ICML 2027](https://icml.cc/Conferences/2027/CallForPapers)
