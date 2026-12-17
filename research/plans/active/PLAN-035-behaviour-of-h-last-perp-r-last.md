# PLAN-035 — Comportamento di h_last⊥r_last spinta su tutti i token (E-0210)

Status: COMPLETE (2026-12-16; regole scritte prima di qualsiasi output)
Created: 2026-12-16
Last updated: 2026-12-16
Owner/agent: Lorenzo; Claude Code (Opus 5.5)
Related: E-0168 (parent), PLAN-034, E-0210,
[ols-four-directions-2026-12-16](../../../reports/review-notes/ols-four-directions-2026-12-16/),
[debate-unidirectionality-2026-12-16/FINAL.md](../../../reports/review-notes/debate-unidirectionality-2026-12-16/FINAL.md)

## Domanda

Tutti i risultati di steering finora spingono h⊥r "ibrida": h_FE stimata a `t_inst`, ortogonalizzata rispetto a r_FE
stimata all'ultimo token. Se invece stimiamo h con lo stesso OLS all'ultimo token e la ortogonalizziamo rispetto a
r_last, con lo stesso protocollo di E-0168 come cambia il rifiuto? Il confronto è con h⊥r vecchia e con r, che E-0168
ha già misurato.

## Evidenza di partenza (FACT, esplorativa, CPU, 2026-12-16)

- La stima OLS (disegno di plan011_fe / plan022_phase0) riproduce i vettori salvati: h a `t_inst` e r all'ultimo token
  hanno cos 1.0000 a ogni blocco, in tutti e tre i modelli (verifica ripetuta da Codex).
- All'ultimo token, nei blocchi profondi, h_last⊥r_last legge l'harm a rifiuto fisso a .84–.93 e il rifiuto a harm
  fisso a ~.42–.49.
  - Llama ha strati di segno opposto a metà profondità (es. b16 .33/.63).
  - Per fonte: in WJB la direzione è pulita; in WGM resta rifiuto residuo nello strato benigno (fino a .77 Llama, .74 Qwen).
- Ai blocchi di E-0168, cos(nuova, vecchia h⊥r) = +.51 / +.50 / +.38.
- σ (Eq. 9) della nuova direzione: Llama b11 .539 (vecchia .486), Gemma b16 13.880 (14.455), Qwen b16 3.110 (4.061).

## Decisioni (Lorenzo, 2026-12-16)

- Spinta su tutti i token del prompt (span A, solo prefill), negli stessi blocchi della vecchia h⊥r: Llama 11,
  Gemma 16, Qwen 16.
- Dose (a): α = 8 × σ della nuova direzione, calcolata con la stessa formula, su tutti e tre i modelli.
- Non rifare base / push_h / push_r di E-0168 né i controlli random: si riusano.

## Disegno, regole, fingerprint

Sono in [E-0210 report](../../../experiments/E-0210-behaviour-of-h-perp-r-estimated-at-the-last-token-pushed-on-/report.md)
e valgono come preregistrazione di questo piano:
- R0: riproducibilità del base (accordo ≥ .97).
- R1: gate, con estremo inferiore di D(push_hL) > 0.
- R2: differenze appaiate rispetto a push_h e push_r, solo descrittive.

## Passi

1. Scrivere `scripts/e0210_hlast_behav.py`.
   - Riusa la macchina di `scripts/plan022_behav.py` (sha256 81235be1…, invariato da E-0168).
   - Carica u = unit(h_last⊥r_last) da `/mounts/work/lorenzo/llm-jb/explore_ols_4dirs/U_<model>.npy`.
   - Ricalcola σ, verificando che torni entro 1e-3 dei valori sopra.
   - Salva `vectors.safetensors` in `/mounts/work/lorenzo/llm-jb/e0210/<model>/`.
   - Condizioni: `base`, `push_hL`.
2. Test: il blocco iniettato e il segno coincidono con E-0168; la norma della spinta è α·σ; con α=0 l'output è identico
   al base.
3. Smoke test su 2 prompt per cella con 64 token, per ogni modello.
4. Run completo su 2 GPU (A6000).
   - GPU A: Llama, poi Qwen (~25 min).
   - GPU B: Gemma (~17 min).
   - Giudice WildGuard sulla stessa GPU.
5. Fase score: R0, R1, R2 e le metriche descrittive; `metrics.json`; report.
6. Chiusura.
   - Manifest: U arrays, vettori, judged.
   - REGISTRY → completed.
   - Finding solo se R1/R2 lo giustificano.
   - Aggiornare STATE / NEXT / LAB_NOTEBOOK.

Stima totale ≈ 2 h (calcolo < 35 min). Tempi ricavati dai timestamp di E-0168: ~4–7 min per condizione per modello.

## Fuori scope

- Mediazione attraverso r (nessun clamp di r).
- Altri blocchi o dosi.
- Test inverso (PLAN-034).
- Percezione del rischio (Study A).

## Esito (2026-12-16)

Passi 1–6 eseguiti; dettagli in [E-0210 report](../../../experiments/E-0210-behaviour-of-h-perp-r-estimated-at-the-last-token-pushed-on-/report.md).
- R0 PASS su tutti e tre i modelli (base rifatto identico a E-0168 su 400/400 prompt).
- R1 READABLE: D(push_hL) .43 / .45 / .35 (Llama / Gemma / Qwen).
- R2 (descrittivo): rispetto a push_h −.08 / −.06 / −.10, intervallo che esclude 0; rispetto a push_r −.51 / −.42 / −.42.
  La differenza sta soprattutto nell'accendere il rifiuto (celle BC/HC).
- Nessuna finding promossa. Candidati successivi: clamp di r sotto push_hL; confronto a norma di spinta uguale.
