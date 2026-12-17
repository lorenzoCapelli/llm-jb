# PLAN-036 — Dove viene usato il segnale di harm dell'ultimo token (E-0212)

Status: DRAFT (regole scritte prima di qualsiasi output; niente lanciato)
Created: 2026-12-17
Owner/agent: Lorenzo; Claude Code (Opus 5.5)
Related: E-0211, E-0210, F-042, PLAN-035; Zhao et al. (arXiv 2507.11878)

## Domanda

In E-0210/E-0211 spingiamo u = h_last⊥r_last su tutti i token del prompt. Il suo effetto passa da r (F-042), ma non
sappiamo dove venga usato: sui token post-istruzione, dove u è stimata (A), oppure perché la spinta sui token
dell'istruzione inserisce harm dove secondo Zhao viene rappresentato (B).

## Decisioni (Lorenzo, 2026-12-17)

- Fare il test di posizione prima di qualsiasi conferma congelata sulla riserva E-0171.
- Il confronto con Zhao resta secondario nel paper, a meno che il risultato sia chiaramente positivo.
- Dose fissa 8σ_u per token (confronto principale), più 16σ_u come braccio descrittivo.

## Disegno e regole

Nel [report di E-0212](../../../experiments/E-0212-position-restricted-push-of-h-last-perp-r-last-post-instruct/report.md),
che vale come preregistrazione:
- **R0:** base uguale a E-0211 (accordo ≥ .97).
- **P1:** uso a TAIL.
- **P2:** mediazione a TAIL.
- **P3:** quote rispetto alla spinta su tutti i token, TAIL − INST, dose doppia.

## Passi

1. `scripts/e0212_hlast_position.py`: riusa `e0211_hlast_mediation` e aggiunge le maschere TAIL e INST alla spinta.
   Test sulle maschere: TAIL = 5 token; INST termina a t_inst; header + INST + TAIL = tutti i token reali.
2. Smoke (2 prompt per cella, 64 token) su tre GPU.
3. Run completo, una GPU libera per modello.
4. Fase score; report; manifest; registro; F-042 aggiornata o nuova finding solo se P1/P2 lo giustificano;
   STATE / NEXT / LAB_NOTEBOOK.

## Fuori scope

- Spinta solo sull'ultimo token (t_post-inst da solo).
- Altri blocchi.
- Conferma sulla riserva (piano successivo).
